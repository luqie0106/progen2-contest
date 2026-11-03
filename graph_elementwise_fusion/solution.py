"""Candidate: no-copy decode attention output merge.

For a single-token decode step the math-SDPA output is [B, heads, 1, head_width]
and contiguous. The inherited path does `transpose(1, 2).contiguous().view(...)`;
because the sequence dimension is 1, the transpose is over a degenerate axis and
`.contiguous()` materializes an identity copy (same linear order). `reshape`
is a bit-identical no-copy view, removing 27 redundant copy launches per step.

This is a single-variable change over the frozen `graph_dataflow_fusion` control:
no attention arithmetic, mask, scale, GEMM, RoPE, cache, residual, prefill or
Benchmark rule changes. Numerically bit-identical; Token/Graph/performance gates
must still be measured on real DCU.
"""
from graph_dataflow_fusion.solution import Solution as Control


class Solution(Control):
    team_name = 'graph_elementwise_fusion'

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
            out = out.reshape(batch, 1, self.width)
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

    @property
    def metadata(self):
        return dict(super().metadata,
                    graph_elementwise_candidate='decode-attention-merge-view',
                    decode_path='unchanged joined GEMM / direct RoPE-KV / math SDPA / no-copy output merge / native fc_out',
                    numerical_acceptance='PENDING_REAL_DCU')
