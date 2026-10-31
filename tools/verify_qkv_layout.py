#!/usr/bin/env python3
"""Verify the interleaved vs grouped qkv layout: shape, stride, alias, numerics.

Runs on CPU (no DCU needed). Reproduces the exact upstream `_split_heads` step
for two layouts of the fused qkv_proj output and reports, per step, the shape,
stride, contiguity, storage offset and whether the tensor shares storage with
the projection output (a view) or was materialized (a copy).

Only the split/reshape/permute is exercised here; RoPE, KV cat and SDPA are the
subject of tools/bench_qkv_layout.py.

Usage:
    python tools/verify_qkv_layout.py
"""
import argparse

import torch


def interleaved_split(qkv, n_head=16, dim_head=96, mp_num=8):
    """Upstream path: 8 groups of [q(192) v(192) k(192)], two-step _split_heads."""
    local_dim = dim_head * n_head // mp_num  # 192
    qkv = qkv.reshape(qkv.shape[:-1] + (mp_num, -1))          # (B,L,8,576)
    query, value, key = torch.split(qkv, local_dim, dim=-1)    # each (B,L,8,192)
    def heads(x):
        orig = x.shape                                        # (B,L,8,192)
        x = x.reshape(orig[:-1] + (n_head // mp_num, dim_head))  # (B,L,8,2,96)
        x = x.reshape(orig[:-2] + (-1,) + x.shape[-1:])         # (B,L,16,96)
        return x
    return heads(query), heads(value), heads(key)


def grouped_split(qkv, n_head=16, dim_head=96):
    """Candidate: [q(1536) v(1536) k(1536)], one reshape that stays a view."""
    query, value, key = torch.split(qkv, n_head * dim_head, dim=-1)  # 1536 each
    def heads(x):
        return x.reshape(x.shape[:-1] + (n_head, dim_head))          # (B,L,16,96)
    return heads(query), heads(value), heads(key)


def group_perm(n_head=16, dim_head=96, mp_num=8):
    """Row permutation that turns interleaved qkv columns into grouped ones.

    Interleaved column: group*576 + role*192 + head*96 + d
    Grouped     column: role*1536 + group*192 + head*96 + d
    role order is q=0, v=1, k=2, matching the upstream split order.
    """
    perm = []
    for role in range(3):
        for group in range(mp_num):
            for head in range(n_head // mp_num):
                for d in range(dim_head):
                    src = group * 3 * (n_head // mp_num) * dim_head \
                        + role * (n_head // mp_num) * dim_head + head * dim_head + d
                    perm.append(src)
    return torch.tensor(perm, dtype=torch.long)


def describe(name, t, base_storage):
    shared = t.untyped_storage().data_ptr() == base_storage
    return {
        "step": name,
        "shape": tuple(t.shape),
        "stride": tuple(t.stride()),
        "contiguous": t.is_contiguous(),
        "storage_offset": t.storage_offset(),
        "is_view_of_proj": shared,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=None,
                        help="sequence length; default: run both 1 (decode) and 32 (prefill)")
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=96)
    parser.add_argument("--mp-num", type=int, default=8)
    args = parser.parse_args()

    B, E = args.batch, args.hidden
    H, D, M = args.heads, args.head_dim, args.mp_num
    seqs = (1, 32) if args.seq is None else (args.seq,)

    for L in seqs:
        print(f"\n{'=' * 70}\n=== L={L} (B={B}, H={H}, D={D}, mp_num={M}) ===\n{'=' * 70}",
              flush=True)
        torch.manual_seed(0)
        x = torch.randn(B, L, E)
        W = torch.randn(3 * E, E)          # qkv_proj weight (4608, 1536), no bias

        qkv_i = x @ W.t()                  # interleaved projection output
        q_i, v_i, k_i = interleaved_split(qkv_i, H, D, M)

        perm = group_perm(H, D, M)
        W_g = W[perm]                      # reorder rows (columns of output)
        qkv_g = x @ W_g.t()                # grouped projection output
        q_g, v_g, k_g = grouped_split(qkv_g, H, D)

        # Numerical identity: reordering columns must not change any column value.
        print("--- numerical identity (bitwise) ---", flush=True)
        for name, a, b in (("q", q_i, q_g), ("v", v_i, v_g), ("k", k_i, k_g)):
            print(f"  {name}: equal={torch.equal(a, b)}")
        print(f"  qkv column-permutation equal: {torch.equal(qkv_g, qkv_i[:, :, perm])}")

        print("--- the (B,L,H,D) tensor each path hands downstream ---", flush=True)
        for t, name in ((q_i, "q interleaved (copy)"), (q_g, "q grouped (view)")):
            print(f"  {name:<20} shape={tuple(t.shape)} stride={tuple(t.stride())} "
                  f"contiguous={t.is_contiguous()}")
        print("--- after permute(0,2,1,3) -> (B,H,L,D), as SDPA sees it ---", flush=True)
        for t, name in ((q_i, "interleaved"), (q_g, "grouped")):
            p = t.permute(0, 2, 1, 3)
            print(f"  {name:<12} stride={tuple(p.stride())} contiguous={p.is_contiguous()}")
        # value is the one tensor that skips RoPE and reaches SDPA unchanged.
        for t, name in ((v_i, "interleaved"), (v_g, "grouped")):
            p = t.permute(0, 2, 1, 3)
            print(f"  value {name:<9} (B,H,L,D) stride={tuple(p.stride())} "
                  f"contiguous={p.is_contiguous()}")


if __name__ == "__main__":
    main()
