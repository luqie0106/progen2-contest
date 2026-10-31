"""Group the fused qkv projection so the head split is a view, not a copy.

Upstream stores the fused projection output as eight interleaved groups of
``[q(192) v(192) k(192)]``.  Splitting q/v/k out of that leaves a 576-element
stride between groups, so the head merge in ``_split_heads`` cannot be a view
and materialises a copy -- 3 copies per layer per decode step, 648 per 8-token
decode window (see ``docs/analysis/copy-attribution/REPORT.md``).

This module reorders the projection rows once at load time to
``[q(1536) v(1536) k(1536)]`` so that split and head merge are views.  Nothing
else changes: same matmul, same RoPE, same KV concatenation, same ``_attn``,
same ``_merge_heads``.

Numerics: permuting the columns leaves every dot product mathematically
identical but changes the fp32 reduction order of the decode projection by
about 2.9e-04 (measured, ``tools/bench_qkv_layout.py``).  Compare tokens, not
bit patterns.

Install after the weights are loaded, not before: the conversion permutes rows
of ``qkv_proj.weight`` in place and marks the module.
"""
from types import MethodType

import torch


def group_perm(n_head=16, dim_head=96, mp_num=8):
    """Row permutation mapping the interleaved projection to the grouped one.

    Interleaved column: ``group*3*local + role*local + head*dim + d`` with
    ``local = (n_head//mp_num) * dim_head``; grouped column:
    ``role*(n_head*dim_head) + group*local + head*dim + d``.  Role order is
    q, v, k, matching the upstream ``torch.split`` order.
    """
    local = (n_head // mp_num) * dim_head
    perm = []
    for role in range(3):
        for group in range(mp_num):
            for head in range(n_head // mp_num):
                for d in range(dim_head):
                    perm.append(group * 3 * local + role * local + head * dim_head + d)
    return torch.tensor(perm, dtype=torch.long)


def _make_forward(pos_emb, rope):
    """Upstream ``ProGenAttention.forward`` with the split/merge replaced."""

    def forward(self, hidden_states, attention_mask=None, layer_past=None,
                head_mask=None, use_cache=False, output_attentions=False):
        qkv = self.qkv_proj(hidden_states)

        # The projection is already [q | v | k], so this split is a view.
        query, value, key = torch.split(qkv, self.embed_dim, dim=-1)
        head_shape = qkv.shape[:-1] + (self.num_attention_heads, self.head_dim)
        query = query.reshape(head_shape)
        key = key.reshape(head_shape)
        value = value.reshape(head_shape).permute(0, 2, 1, 3)

        seq_len = key.shape[1]
        offset = 0
        if layer_past is not None:
            offset = layer_past[0].shape[-2]
            seq_len += offset

        if self.rotary_dim is not None:
            k_rot = key[:, :, :, : self.rotary_dim]
            k_pass = key[:, :, :, self.rotary_dim:]
            q_rot = query[:, :, :, : self.rotary_dim]
            q_pass = query[:, :, :, self.rotary_dim:]

            sincos = pos_emb(k_rot, 1, seq_len=seq_len)
            k_rot = rope(k_rot, sincos, offset=offset)
            q_rot = rope(q_rot, sincos, offset=offset)

            key = torch.cat([k_rot, k_pass], dim=-1)
            query = torch.cat([q_rot, q_pass], dim=-1)
        else:
            sincos = pos_emb(key, 1, seq_len=seq_len)
            key = rope(key, sincos, offset=offset)
            query = rope(query, sincos, offset=offset)

        key = key.permute(0, 2, 1, 3)
        query = query.permute(0, 2, 1, 3)

        if layer_past is not None:
            past_key = layer_past[0]
            past_value = layer_past[1]
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        present = (key, value) if use_cache is True else None

        attn_output, attn_weights = self._attn(query, key, value, attention_mask, head_mask)
        attn_output = self._merge_heads(attn_output, self.num_attention_heads, self.head_dim)
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs

    return forward


def install_grouped_qkv(model, attention_type):
    """Convert every attention module; returns the number converted."""
    from models.progen.modeling_progen import apply_rotary_pos_emb, fixed_pos_embedding

    count = 0
    for module in model.modules():
        if not isinstance(module, attention_type):
            continue
        if getattr(module, "_qkv_grouped", False):
            raise RuntimeError("module was already converted to the grouped layout")

        weight = module.qkv_proj.weight
        if weight.shape[0] != 3 * module.embed_dim:
            raise ValueError(
                f"qkv_proj has {weight.shape[0]} rows, expected {3 * module.embed_dim}")
        if module.num_attention_heads % 8:
            raise ValueError(
                f"{module.num_attention_heads} heads are not divisible by the upstream mp_num=8")

        perm = group_perm(module.num_attention_heads, module.head_dim).to(weight.device)
        with torch.no_grad():
            weight.data = weight.data[perm].contiguous()

        module._qkv_grouped = True
        module.forward = MethodType(_make_forward(fixed_pos_embedding, apply_rotary_pos_emb),
                                    module)
        count += 1

    if not count:
        raise RuntimeError("No attention modules matched; nothing was converted")
    return count
