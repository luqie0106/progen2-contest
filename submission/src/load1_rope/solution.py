"""Load1: fused RoPE + KV scatter inside the width-17 verifier Graph.

Replaces rotate() x2, the q/k transposes and the two scatters with one Triton launch
(load1_rope.kernel; requires load1_rope/probe.py to show q / K rows / V rows bitwise equal). Active
only while the Load1 verifier Graph is warmed and captured; the body is batched._verify_rows with
those lines replaced. Load2/3/4 unchanged.
"""
from joined_b4_rope.solution import Solution as Accepted
from load1_rope.kernel import verify_rope


class Solution(Accepted):
    team_name = 'load1_rope'
    _rope_fused_on = False
    _rope_fused_calls = 0
    _rope_fused_captured = False

    def _prepare_verify_graph(self, batch, capacity):
        if not hasattr(self, '_tiled_q'):
            return super()._prepare_verify_graph(batch, capacity)
        self._rope_fused_on, self._rope_fused_calls = True, 0
        try:
            return super()._prepare_verify_graph(batch, capacity)
        finally:
            self._rope_fused_on = False
            self._rope_fused_captured = self._rope_fused_calls > 0

    def _verify_rows(self, inputs, positions, sizes, single_native=False):
        if self._rope_fused_on and self._eager_rows and not single_native:
            return self._verify_rows_fused(inputs, positions, sizes)
        return super()._verify_rows(inputs, positions, sizes, single_native)

    def _verify_rows_fused(self, inputs, positions, sizes):
        import torch
        from torch.nn import functional as F
        from cross_module_gemm.core import project

        batch, width = inputs.shape
        absolute = (positions[:, None] + torch.arange(width, device=self.device)[None, :]).contiguous()
        cache_positions = torch.arange(self._row_keys[0].shape[2], device=self.device)
        mask = ((cache_positions[None, None, :] <= absolute[:, :, None])
                & (cache_positions[None, None, :] < (positions + sizes)[:, None, None]))
        h = self.model.transformer.drop(self.model.transformer.wte(inputs))
        for layer, block in enumerate(self.blocks):
            x = block.ln_1(h)
            qkv, mlp_input = project(x, self._joined_weights[layer], self._joined_biases[layer], self.width)
            q, v, k = qkv.split(self.width, dim=-1)
            shape = (batch, width, self.heads, self.head_width)
            keys, values = self._row_keys[layer][:batch], self._row_values[layer][:batch]
            q = verify_rope(q.view(shape), k.view(shape), v.view(shape), absolute, self.sin, self.cos,
                            self.max_len, keys, values)
            self._rope_fused_calls += 1
            out = F.scaled_dot_product_attention(q, keys, values,
                attn_mask=mask[:, None], dropout_p=0.0, is_causal=False, scale=self.scales[layer])
            out = out.transpose(1, 2).contiguous().view(batch, width, self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            mlp = block.mlp
            mlp_out = mlp.dropout(mlp.fc_out(mlp.act(mlp_input)))
            h = out + mlp_out + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))
        return self.allowed_ids[logits.index_select(-1, self.allowed_ids).argmax(dim=-1)]

    @property
    def metadata(self):
        return dict(super().metadata, load1_rope='Load1 verifier Graph: fused RoPE + KV scatter')
