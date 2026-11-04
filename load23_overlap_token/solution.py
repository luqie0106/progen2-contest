"""Experimental per-layer attention/MLP overlap for Load2 and Load3."""
from fc_out_integration.solution import Solution as Integration


class Solution(Integration):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self._overlap_stream = torch.cuda.Stream(device=self.device)
        self._overlap_active = False

    def generate(self, prefixes, max_new_tokens):
        if (len(prefixes), int(max_new_tokens)) in ((1, 256), (4, 64)) and getattr(self, '_overlap_active', False):
            self._step = self._fused_step
            self._overlap_active = False
            self._graph = None
        return super().generate(prefixes, max_new_tokens)

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        active = (batch, capacity, getattr(self, '_fc_request_tokens', 0)) in (
            (8, 288, 256), (4, 544, 512)) and hasattr(self, '_overlap_stream')
        if active != getattr(self, '_overlap_active', False):
            self._graph = None
        self._overlap_active = active
        if active:
            self._step = self._overlap_step

    def _overlap_step(self):
        import torch
        batch = self._key[0]
        self._clean = False
        index = self._position.view(1)
        self._visible.index_fill_(0, index, True)
        h = self.model.transformer.drop(self.model.transformer.wte(self._input))
        main = torch.cuda.current_stream(self.device)
        branch = self._overlap_stream
        for layer, block in enumerate(self.blocks):
            if layer == 0:
                x = block.ln_1(h)
            qkv, mlp_input = self._joined_projection(layer, x)
            branch.wait_stream(main)
            mlp_input.record_stream(branch)
            with torch.cuda.stream(branch):
                mlp_out = self._joined_tail(layer, mlp_input)
            q, v, k = qkv.split(self.width, dim=-1)
            shape = (batch, 1, self.heads, self.head_width)
            q = self._rope_cache(q.view(shape), k.view(shape), v.view(shape),
                                 self.sin, self.cos, self._position,
                                 self._keys[layer], self._values[layer]).transpose(1, 2)
            out = self._attention_fn(q, self._keys[layer], self._values[layer],
                                     self._visible, self.scales[layer])
            out = out.transpose(1, 2).contiguous().view(batch, 1, self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            main.wait_stream(branch)
            mlp_out.record_stream(main)
            if layer + 1 < len(self.blocks):
                ln = self.blocks[layer + 1].ln_1
                h, x = self._compiled_tail(out, mlp_out, h, ln.weight, ln.bias, ln.eps)
            else:
                h = out + mlp_out + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))[:, 0]
        self._last_logits = logits
        self._decode_logits = logits
        choice = logits.index_select(-1, self.allowed_ids).argmax(dim=-1)
        token = self.allowed_ids.index_select(0, choice).view(batch, 1)
        self._tokens.index_copy_(1, self._counter.view(1), token)
        self._input.copy_(token)
        self._position.add_(1)
        self._counter.add_(1)
