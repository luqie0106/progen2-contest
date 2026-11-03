"""B1 prompt-lookup prototype on the latest FP32 integration.

Single-token misses use the unmodified integrated Graph. Verification uses
general-shape FP32 joined GEMM, paired RoPE, math SDPA and ATen fc_out, since
the integrated native MLP and fused attention plans require sequence length 1.
"""
import time

from long_kv_attention.solution import Solution as Control
from multi_token_verification.lookup import accept, propose


class Solution(Control):
    team_name = 'multi_token_verification_b1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_k = 4
        self.profile_iterations = False
        self.iterations = []
        self.phase_times = {}

    def _verify(self, inputs, position):
        """Stage KV at absolute positions, masking all uncommitted suffix data."""
        import torch
        from torch.nn import functional as F
        from qk_joint_rope.core import apply_joint
        from cross_module_gemm.core import project

        size = inputs.shape[1]
        shape = (1, size, self.heads, self.head_width)
        stop = position + size
        positions = torch.arange(position, stop, device=self.device)
        mask = torch.arange(self._key[1], device=self.device)[None, :] <= positions[:, None]
        h = self.model.transformer.drop(self.model.transformer.wte(inputs))
        for layer, block in enumerate(self.blocks):
            x = block.ln_1(h)
            # The integrated compiled GEMM is specialized for [B,1,D]. The
            # existing general joined projection preserves its Q,V,K layout.
            qkv, mlp_input = project(x, self._joined_weights[layer],
                                     self._joined_biases[layer], self.width)
            q, v, k = qkv.split(self.width, dim=-1)
            q, k = apply_joint(q.view(shape), k.view(shape), (self.sin, self.cos), position)
            self._keys[layer][:, :, position:stop].copy_(k.transpose(1, 2))
            self._values[layer][:, :, position:stop].copy_(v.view(shape).transpose(1, 2))
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), self._keys[layer], self._values[layer],
                attn_mask=mask.view(1, 1, size, -1), dropout_p=0.0,
                is_causal=False, scale=self.scales[layer])
            out = out.transpose(1, 2).contiguous().view(1, size, self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            mlp = block.mlp
            h = out + mlp.dropout(mlp.fc_out(mlp.act(mlp_input))) + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))
        choices = logits.index_select(-1, self.allowed_ids).argmax(dim=-1)
        return self.allowed_ids[choices]

    def prepare_verifier(self, max_k=16):
        """Compile all B1 verification widths on input-independent dummy data."""
        import torch
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate(1, 288)
            for size in range(2, max_k + 2):
                for position in (32, 33):
                    self._verify(torch.zeros((1, size), dtype=torch.long, device=self.device), position)
            torch.cuda.synchronize(self.device)
            self.reset()

    def generate(self, prefixes, max_new_tokens):
        import torch
        prefixes = self._check_prefixes(prefixes)
        count = int(max_new_tokens)
        if len(prefixes) != 1:
            raise ValueError('Gate 0/1 prototype supports B1 only')
        if count <= 0 or self.candidate_k not in (4, 8, 16):
            raise ValueError('Expected positive generation count and K=4/8/16')
        encoded = self.tokenizer.encode(prefixes[0]).ids
        length = len(encoded)
        if not length or length + count > self.max_len:
            raise ValueError('Invalid context length')
        self.iterations = []
        self.phase_times = {}
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate(1, length + count)
            if not self._clean:
                self.reset()
            if count > 1 and self._graph is None:
                self._capture()
            self._clean = False
            self._request = None
            self._last_replays = 0
            started = time.perf_counter()
            current = torch.tensor([encoded], dtype=torch.long, device=self.device)
            result = self.model(input_ids=current, use_cache=True, output_attentions=False,
                                output_hidden_states=False, return_dict=True)
            for layer, (key, value) in enumerate(result.past_key_values):
                self._keys[layer][:, :, :length].copy_(key)
                self._values[layer][:, :, :length].copy_(value)
            logits = result.logits[:, -1]
            first = self.allowed_ids[logits.index_select(-1, self.allowed_ids).argmax(dim=-1)]
            self._tokens[:, 0].copy_(first)
            self._input.copy_(first.view(1, 1))
            self._position.fill_(length)
            self._counter.fill_(1)
            self._visible[:length].fill_(True)
            history = encoded + first.cpu().tolist()
            del result
            self.phase_times['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
            generated, position = 1, length
            decode_started = time.perf_counter()
            while generated < count:
                iteration_started = time.perf_counter()
                candidates = propose(history, min(self.candidate_k, count - generated - 1))
                lookup_s = time.perf_counter() - iteration_started
                events = None
                if self.profile_iterations:
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    events[0].record()
                launch_started = time.perf_counter()
                if candidates:
                    inputs = torch.tensor([[history[-1]] + candidates], dtype=torch.long, device=self.device)
                    predictions = self._verify(inputs, position)
                else:
                    self._graph.replay()
                    self._last_replays += 1
                    predictions = self._tokens[:, generated:generated + 1]
                if events:
                    events[1].record()
                enqueue_s = time.perf_counter() - launch_started
                sync_started = time.perf_counter()
                actual = predictions[0].cpu().tolist()
                sync_s = time.perf_counter() - sync_started
                manage_started = time.perf_counter()
                emitted, matched = accept(candidates, actual)
                advanced = len(emitted)
                if candidates:
                    self._tokens[:, generated:generated + advanced].copy_(predictions[:, :advanced])
                    self._input.copy_(predictions[:, advanced - 1:advanced])
                    self._position.fill_(position + advanced)
                    self._counter.fill_(generated + advanced)
                    self._visible.zero_()
                    self._visible[:position + advanced].fill_(True)
                history.extend(emitted)
                generated += advanced
                position += advanced
                if events:
                    events[2].record()
                self.iterations.append(dict(candidates=len(candidates), accepted=matched,
                    advanced=advanced, logical_kv_length=position, lookup_wall_s=lookup_s,
                    model_enqueue_wall_s=enqueue_s, download_sync_wall_s=sync_s,
                    management_enqueue_wall_s=time.perf_counter() - manage_started,
                    iteration_wall_s=time.perf_counter() - iteration_started, events=events))
            tokens = self._tokens[:, :count].cpu().tolist()
            self.phase_times['decode_wall_s'] = time.perf_counter() - decode_started
            self._request = dict(batch=1, prefix=length, generated=count)
        return [''.join(self._output_chars[int(token)] for token in tokens[0])]

    def take_metrics(self):
        """Resolve optional device events strictly after the complete timed call."""
        import torch
        torch.cuda.synchronize(self.device)
        rows = []
        for iteration in self.iterations:
            row = dict(iteration)
            events = row.pop('events')
            if events:
                row['model_stream_ms'] = events[0].elapsed_time(events[1])
                row['commit_stream_interval_ms'] = events[1].elapsed_time(events[2])
            rows.append(row)
        return dict(phases=dict(self.phase_times), iterations=rows,
                    logical_kv_length=int(self._position.item()),
                    generated=int(self._counter.item()),
                    kv_fp32=all(t.dtype == torch.float32 for t in (*self._keys, *self._values)))
