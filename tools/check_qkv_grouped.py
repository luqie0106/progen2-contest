#!/usr/bin/env python3
"""CPU checks for the grouped qkv conversion (no DCU needed).

Verifies, on a tiny model:

1. the row permutation is a bijection and its inverse restores the weight;
2. after conversion the split output is a view of the projection output,
   while upstream's ``_split_heads`` result is a copy;
3. full-sequence logits and an incremental decode step match the unmodified
   model (on CPU the arithmetic is deterministic, so this is exact);
4. installing twice is refused instead of double-permuting the weight.

Usage:
    python tools/check_qkv_grouped.py
"""
import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "progen2"))

from models.progen.configuration_progen import ProGenConfig  # noqa: E402
from models.progen.modeling_progen import ProGenAttention, ProGenForCausalLM  # noqa: E402

from qkv_grouped.core import group_perm, install_grouped_qkv  # noqa: E402


def build():
    # 16 heads with mp_num=8 puts two heads in each interleaved group, which is
    # what makes upstream's head merge copy.  Fewer heads would hide it.
    config = ProGenConfig(n_embd=128, n_head=16, n_layer=2, n_inner=256,
                          rotary_dim=8, vocab_size=256, n_positions=64)
    model = ProGenForCausalLM(config)
    model.eval()
    return model


def permuted(model):
    converted = copy.deepcopy(model)
    count = install_grouped_qkv(converted, ProGenAttention)
    return converted, count


def main():
    torch.manual_seed(0)
    model = build()
    grouped, count = permuted(model)
    print(f"converted modules: {count}")
    assert count == sum(1 for m in model.modules() if isinstance(m, ProGenAttention))

    # 1. permutation is a bijection and invertible
    n_head, dim_head, mp_num = 16, 8, 8
    perm = group_perm(n_head, dim_head, mp_num)
    assert perm.numel() == 3 * n_head * dim_head
    assert sorted(perm.tolist()) == list(range(perm.numel())), "permutation is not a bijection"
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel())
    w0 = model.transformer.h[0].attn.qkv_proj.weight.data
    w1 = grouped.transformer.h[0].attn.qkv_proj.weight.data
    assert torch.equal(w1[inverse], w0), "inverse permutation does not restore the weight"
    print("permutation: bijection and inverse restore the weight")

    # 2. the head merge is a view only in the grouped model
    attn = model.transformer.h[0].attn
    x = torch.randn(2, 5, attn.embed_dim)
    n_head, dim_head = attn.num_attention_heads, attn.head_dim
    with torch.no_grad():
        qkv_plain = attn.qkv_proj(x)
        # upstream: 8 interleaved groups of [q v k], split by local dim
        local = attn.head_dim * attn.num_attention_heads // 8
        split_groups = qkv_plain.reshape(qkv_plain.shape[:-1] + (8, -1))
        plain_q = torch.split(split_groups, local, dim=-1)[0]
        plain_heads = attn._split_heads(plain_q, n_head, dim_head, 8)
        qkv_grouped = grouped.transformer.h[0].attn.qkv_proj(x)
        grouped_split = torch.split(qkv_grouped, attn.embed_dim, dim=-1)[0]
        grouped_heads = grouped_split.reshape(grouped_split.shape[:-1] + (n_head, dim_head))
    shares_plain = plain_heads.untyped_storage().data_ptr() == qkv_plain.untyped_storage().data_ptr()
    shares_grouped = (grouped_heads.untyped_storage().data_ptr()
                      == qkv_grouped.untyped_storage().data_ptr())
    assert not shares_plain, "upstream _split_heads unexpectedly avoided the copy"
    assert shares_grouped, "grouped head merge is not a view of the projection output"
    print("grouped head merge shares the projection storage; upstream copies")

    # 3. logits and an incremental decode step match the unmodified model
    ids = torch.randint(0, 255, (2, 9))
    with torch.no_grad():
        logits_plain = model(ids, use_cache=True, return_dict=False)
        logits_grouped = grouped(ids, use_cache=True, return_dict=False)
    assert torch.equal(logits_plain[0], logits_grouped[0]), "full-sequence logits differ"
    print("full-sequence logits: bitwise equal")

    past_plain, past_grouped = logits_plain[1], logits_grouped[1]
    for layer in range(len(past_plain)):
        for part in range(2):
            assert torch.equal(past_plain[layer][part], past_grouped[layer][part]), \
                f"kv cache differs at layer {layer} part {part}"
    print("kv cache: bitwise equal")

    with torch.no_grad():
        step_plain = model(ids[:, -1:], past_key_values=past_plain, use_cache=True, return_dict=False)
        step_grouped = grouped(ids[:, -1:], past_key_values=past_grouped, use_cache=True,
                               return_dict=False)
    assert torch.equal(step_plain[0], step_grouped[0]), "decode step logits differ"
    print("decode step logits: bitwise equal")

    # 4. installing twice is refused
    try:
        install_grouped_qkv(grouped, ProGenAttention)
    except RuntimeError as exc:
        print(f"double install refused: {exc}")
    else:
        raise AssertionError("second install was accepted")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
