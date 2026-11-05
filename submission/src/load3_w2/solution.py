"""Load3 (B4/G512): two-token synchronized verification Graph, device-resident control.

Each replay feeds every row [pending, draft] at positions P and P + 1, where draft is the row's token
before pending (period-2 / run continuation, request-local). M = 8 rows go through the accepted
one-launch Joined (no RoPE), the width-2 verifier RoPE + KV store, a two-query split-KV attention and
the merged out_proj + fc_out GEMV. If every row's draft equals its first prediction, both predictions
are committed (advance 2), otherwise only the first (advance 1); the rejected slot P + 1 is rewritten
by the next replay before any query can see it. All state updates run on the device; the host only
reads the counter between bursts of replays that cannot overshoot by more than one token.
Load1/2/4 unchanged. Numerics differ from the accepted single-step path (summation order).
"""
import torch

from prefill_graph.solution import Solution as Accepted
from hip_gemv.runtime import gemv_joined, gemv_tiled_bk2
from load1_rope.kernel import verify_rope
from load3_w2.kernel import attention2

ROUTE = (4, 512)
CAPACITY = 32 + 512 + 4
KSPLIT = 8
OUTFC = (8, 10)  # accepted merged out_proj+fc_out config for M = 8
TILE, SPLITS = 64, 8


class Solution(Accepted):
    team_name = 'load3_w2'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        batch = ROUTE[0]
        dev = self.device
        with torch.cuda.device(dev), torch.inference_mode():
            shape = (batch, self.heads, CAPACITY, self.head_width)
            self._w2_keys = [torch.zeros(shape, dtype=torch.float32, device=dev) for _ in self.blocks]
            self._w2_values = [torch.zeros_like(k) for k in self._w2_keys]
            self._w2_pend = torch.zeros(batch, dtype=torch.long, device=dev)
            self._w2_prev = torch.zeros(batch, dtype=torch.long, device=dev)
            self._w2_pos = torch.zeros((), dtype=torch.long, device=dev)
            self._w2_count = torch.zeros((), dtype=torch.long, device=dev)
            self._w2_tokens = torch.zeros((batch, CAPACITY), dtype=torch.long, device=dev)
            self._w2_pair = torch.arange(2, dtype=torch.long, device=dev)
            self._w2_dirty = True
            self._w2_clear()
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._w2_clear()
                    self._w2_pos.fill_(32)
                    self._w2_count.fill_(1)
                    self._w2_round()
            torch.cuda.current_stream(dev).wait_stream(stream)
            torch.cuda.synchronize(dev)
            self._w2_clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._w2_round()
            torch.cuda.synchronize(dev)
            self._w2_graph = graph
            self._w2_clear()
        self._w2_rounds = 0
        print('LOAD3_W2_GRAPH_CAPTURED batch=%d capacity=%d' % (batch, CAPACITY), flush=True)

    def _w2_clear(self):
        if not self._w2_dirty:
            return
        for tensor in (*self._w2_keys, *self._w2_values):
            tensor.zero_()
        for tensor in (self._w2_pend, self._w2_prev, self._w2_pos, self._w2_count, self._w2_tokens):
            tensor.zero_()
        self._w2_dirty = False

    def reset(self):
        super().reset()
        if getattr(self, '_w2_keys', None) is not None:
            with torch.cuda.device(self.device), torch.inference_mode():
                self._w2_clear()

    def _w2_round(self):
        from torch.nn import functional as F
        self._w2_dirty = True
        batch, width = ROUTE[0], self.width
        rows = batch * 2
        inputs = torch.stack((self._w2_pend, self._w2_prev), dim=1)            # [B, 2]
        absolute = (self._w2_pos + self._w2_pair).expand(batch, 2).contiguous()  # [B, 2]
        h = self.model.transformer.drop(self.model.transformer.wte(inputs))   # [B, 2, 1536]
        for layer, block in enumerate(self.blocks):
            x = block.ln_1(h).reshape(rows, width)
            qkv = torch.empty((rows, 4608), device=x.device, dtype=torch.float32)
            mlp = torch.empty((rows, 6144), device=x.device, dtype=torch.float32)
            gemv_joined(x, self._tiled_q[layer], self._tiled_mlp[layer], self._joined_biases[layer],
                        qkv, mlp, KSPLIT)
            q, v, k = qkv.view(batch, 2, 3 * width).split(width, dim=-1)
            head_shape = (batch, 2, self.heads, self.head_width)
            keys, values = self._w2_keys[layer], self._w2_values[layer]
            q = verify_rope(q.view(head_shape), k.view(head_shape), v.view(head_shape), absolute,
                            self.sin, self.cos, self.max_len, keys, values)
            attn = attention2(q, keys, values, self._w2_pos, scale=self.scales[layer], tile=TILE, splits=SPLITS)
            out = torch.empty((rows, width), device=x.device, dtype=torch.float32)
            fc = self._fixed_fc_out[layer]
            gemv_tiled_bk2(attn.view(rows, width), self._half_out[layer].tiled, mlp, fc.tiled, fc.bias,
                           out, *OUTFC)
            h = out.view(batch, 2, width) + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))
        choice = logits.index_select(-1, self.allowed_ids).argmax(dim=-1)
        predicted = self.allowed_ids.index_select(0, choice.reshape(-1)).view(batch, 2)
        p0, p1 = predicted[:, 0], predicted[:, 1]
        ok = (self._w2_prev == p0).all()
        step = ok.long() + 1
        self._w2_tokens.index_copy_(1, self._w2_count + self._w2_pair, predicted)
        new_prev = torch.where(ok, p0, self._w2_pend)
        new_pend = torch.where(ok, p1, p0)
        self._w2_prev.copy_(new_prev)
        self._w2_pend.copy_(new_pend)
        self._w2_pos.add_(step)
        self._w2_count.add_(step)

    def generate(self, prefixes, max_new_tokens):
        prefixes = self._check_prefixes(prefixes)
        count = int(max_new_tokens)
        if (len(prefixes), count) != ROUTE:
            return super().generate(prefixes, count)
        encoded = [self.tokenizer.encode(p).ids for p in prefixes]
        length = len(encoded[0])
        if length != 32 or any(len(row) != length for row in encoded):
            raise ValueError('Load3 W2 route requires B4 x 32 prefixes')
        self._last_route = 'load3-w2'
        with torch.cuda.device(self.device), torch.inference_mode():
            self._w2_clear()
            self._w2_dirty = True
            current = torch.tensor(encoded, dtype=torch.long, device=self.device)
            with self._math():
                result = self.model(input_ids=current, use_cache=True, output_attentions=False,
                                    output_hidden_states=False, return_dict=True)
            for layer, (k, v) in enumerate(result.past_key_values):
                self._w2_keys[layer][:, :, :length].copy_(k)
                self._w2_values[layer][:, :, :length].copy_(v)
            logits = result.logits[:, -1]
            first = self.allowed_ids.index_select(0, logits.index_select(-1, self.allowed_ids).argmax(dim=-1))
            del result
            self._w2_tokens[:, 0].copy_(first)
            self._w2_pend.copy_(first)
            self._w2_prev.copy_(current[:, -1])
            self._w2_pos.fill_(length)
            self._w2_count.fill_(1)
            done, rounds = 1, 0
            while done < count:
                burst = (count - done + 1) // 2
                for _ in range(burst):
                    self._w2_graph.replay()
                rounds += burst
                done = int(self._w2_count.item())
            self._w2_rounds = rounds
            tokens = self._w2_tokens[:, :count].cpu().tolist()
        return [''.join(self._output_chars[int(t)] for t in row) for row in tokens]

    @property
    def metadata(self):
        return dict(super().metadata, load3_w2='B4 two-token synchronized verifier Graph (device control)')
