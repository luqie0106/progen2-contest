"""Candidate A: joint RoPE writes K/V directly into the static Graph cache."""
from cross_module_gemm.solution import Solution as Control


class Solution(Control):
    team_name = 'graph_dataflow_fusion'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from graph_dataflow_fusion.kernel import apply_rope_cache
        self._rope_cache = apply_rope_cache
        # Compile this candidate's four public shape specializations before generate.
        import torch
        with torch.inference_mode():
            position = torch.zeros((), dtype=torch.long, device=self.device)
            for batch, capacity in ((1, 288), (8, 288), (4, 544), (4, 576)):
                packed = torch.zeros((batch, 1, 7*self.width), device=self.device)
                q, v, k = packed[..., :3*self.width].split(self.width, dim=-1)
                shape = (batch, 1, self.heads, self.head_width)
                cache = torch.zeros((batch, self.heads, capacity, self.head_width), device=self.device)
                self._rope_cache(q.view(shape), k.view(shape), v.view(shape),
                                 self.sin, self.cos, position, cache, torch.zeros_like(cache))
            torch.cuda.synchronize(self.device)

    @property
    def metadata(self):
        return dict(super().metadata, graph_dataflow_candidate='A-rope-direct-kv',
                    decode_path='joined QKV/fc_in / joint RoPE direct KV stores / math SDPA / native fc_out',
                    numerical_acceptance='PENDING_REAL_DCU')

    def _step(self):
        import torch
        from torch.nn import functional as F
        batch = self._key[0]
        self._clean = False
        index = self._position.view(1)
        self._visible.index_fill_(0, index, True)
        h = self.model.transformer.drop(self.model.transformer.wte(self._input))
        for layer, block in enumerate(self.blocks):
            x = block.ln_1(h)
            qkv, mlp_input = self._joined_projection(layer, x)
            q, v, k = qkv.split(self.width, dim=-1)
            shape = (batch, 1, self.heads, self.head_width)
            q = self._rope_cache(q.view(shape), k.view(shape), v.view(shape),
                                 self.sin, self.cos, self._position,
                                 self._keys[layer], self._values[layer]).transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q, self._keys[layer], self._values[layer],
                attn_mask=self._visible.view(1, 1, 1, -1), dropout_p=0.0,
                is_causal=False, scale=self.scales[layer])
            out = out.transpose(1, 2).contiguous().view(batch, 1, self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            h = out + self._joined_tail(layer, mlp_input) + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))[:, 0]
        self._last_logits = logits
        self._decode_logits = logits
        choice = logits.index_select(-1, self.allowed_ids).argmax(dim=-1)
        token = self.allowed_ids.index_select(0, choice).view(batch, 1)
        self._tokens.index_copy_(1, self._counter.view(1), token)
        self._input.copy_(token)
        self._position.add_(1)
        self._counter.add_(1)
