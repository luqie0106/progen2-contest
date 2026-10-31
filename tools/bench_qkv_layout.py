#!/usr/bin/env python3
"""Micro-benchmark: interleaved vs grouped qkv layout, full attention-core path.

Runs the real projection -> split/heads -> RoPE -> KV cat -> SDPA(math) -> merge
pipeline at prefill and decode shapes for both layouts and reports device time,
kernel-symbol counts (copy / cat / other) and whether the outputs are bit-equal.

Only the layout differs between the two runs: the grouped run reorders the
projection weight rows so the split becomes a view, while the interleaved run
uses the upstream two-step _split_heads that materializes a copy.

Usage (on the DCU):
    python tools/bench_qkv_layout.py --device cuda:0
"""
import argparse
import collections

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def group_perm(n_head=16, dim_head=96, mp_num=8):
    perm = []
    for role in range(3):
        for group in range(mp_num):
            for head in range(n_head // mp_num):
                for d in range(dim_head):
                    src = (group * 3 * (n_head // mp_num) * dim_head
                           + role * (n_head // mp_num) * dim_head + head * dim_head + d)
                    perm.append(src)
    return torch.tensor(perm, dtype=torch.long)


def split_heads_interleaved(qkv, n_head, dim_head, mp_num):
    local_dim = dim_head * n_head // mp_num
    qkv = qkv.reshape(qkv.shape[:-1] + (mp_num, -1))
    query, value, key = torch.split(qkv, local_dim, dim=-1)
    def heads(x):
        orig = x.shape
        x = x.reshape(orig[:-1] + (n_head // mp_num, dim_head))
        return x.reshape(orig[:-2] + (-1,) + x.shape[-1:])
    return heads(query), heads(value), heads(key)


def split_heads_grouped(qkv, n_head, dim_head):
    query, value, key = torch.split(qkv, n_head * dim_head, dim=-1)
    def heads(x):
        return x.reshape(x.shape[:-1] + (n_head, dim_head))
    return heads(query), heads(value), heads(key)


def fixed_pos_embedding(rotary, seq_len, offset, device):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary, 2, device=device) / rotary))
    sinusoid_inp = torch.einsum("i , j -> i j",
                                torch.arange(offset, offset + seq_len, device=device).float(),
                                inv_freq)
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


def apply_rotary(x, sin, cos, offset=0):
    sin = sin[None, offset:offset + x.shape[1], None, :].repeat_interleave(2, 3)
    cos = cos[None, offset:offset + x.shape[1], None, :].repeat_interleave(2, 3)
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    rotated = torch.stack((-x2, x1), axis=-1).flatten(-2)
    return (x * cos) + (rotated * sin)


def rotary_cat(x_rot, x, rotary):
    return torch.cat([x_rot, x[..., rotary:]], dim=-1)


def merge_heads(t):
    t = t.permute(0, 2, 1, 3).contiguous()
    return t.view(t.shape[0], t.shape[1], -1)


def forward(x, weight, layout, kv=None, offset=0, rotary=48, n_head=16, dim_head=96, mp_num=8):
    """Full attention-core path for one sequence chunk; returns merged output."""
    qkv = x @ weight.t()
    if layout == "interleaved":
        q, v, k = split_heads_interleaved(qkv, n_head, dim_head, mp_num)
    else:
        q, v, k = split_heads_grouped(qkv, n_head, dim_head)

    sin, cos = fixed_pos_embedding(rotary, x.shape[1], offset, x.device)
    q = rotary_cat(apply_rotary(q[..., :rotary], sin, cos, offset), q, rotary)
    k = rotary_cat(apply_rotary(k[..., :rotary], sin, cos, offset), k, rotary)

    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)

    if kv is not None:
        k = torch.cat((kv[0], k), dim=-2)
        v = torch.cat((kv[1], v), dim=-2)

    q_len, k_len = q.shape[-2], k.shape[-2]
    causal = q_len == k_len and q_len > 1
    scale = 1.0 / (dim_head ** 0.5)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0,
                                             is_causal=causal, scale=scale)
    return merge_heads(out)


def timeit(fn, warmup, iters, device):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(device)
    return start.elapsed_time(end) / iters


def kernel_counts(fn, device):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize(device)
    buckets = collections.Counter()
    for e in prof.key_averages():
        n = e.key
        if "copy" in n.lower() or "Copy" in n or "Cat" in n:
            buckets["copy/cat"] += 1
        elif "elementwise" in n or "Cijk" in n or "gemm" in n.lower():
            buckets["gemm/elementwise"] += 1
        else:
            buckets["other"] += 1
    return dict(buckets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prefill-seq", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=96)
    parser.add_argument("--rotary", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    device = torch.device(args.device)
    assert device.type == "cuda" and torch.cuda.is_available()
    torch.cuda.set_device(device)

    B, Lp, E = args.batch, args.prefill_seq, args.hidden
    H, D, R = args.heads, args.head_dim, args.rotary
    torch.manual_seed(0)
    W = torch.randn(3 * E, E, device=device)
    perm = group_perm(H, D).to(device)
    W_g = W[perm]

    # decode KV cache from a prefill of length Lp
    xp = torch.randn(B, Lp, E, device=device)
    with torch.inference_mode():
        qkv_p = xp @ W.t()
        _, v_p, k_p = split_heads_interleaved(qkv_p, H, D, 8)
        sin, cos = fixed_pos_embedding(R, Lp, 0, device)
        k_p = rotary_cat(apply_rotary(k_p[..., :R], sin, cos, 0), k_p, R)
        k_p = k_p.permute(0, 2, 1, 3).contiguous()
        v_p = v_p.permute(0, 2, 1, 3).contiguous()
    kv = (k_p, v_p)

    for L, offset, causal_kv in ((Lp, 0, None), (1, Lp, kv)):
        label = "prefill" if causal_kv is None else "decode"
        x = torch.randn(B, L, E, device=device)
        print(f"\n===== {label} (B={B}, L={L}) =====", flush=True)
        results = {}
        for layout, weight in (("interleaved", W), ("grouped", W_g)):
            def run(weight=weight, layout=layout):
                return forward(x, weight, layout, causal_kv, offset, R, H, D)
            with torch.inference_mode():
                out = run()
                ms = timeit(run, args.warmup, args.iters, device)
            results[layout] = (out, ms)
            print(f"  {layout:<12} device={ms:.4f} ms/call", flush=True)
        with torch.inference_mode():
            equal = torch.equal(results["interleaved"][0], results["grouped"][0])
        print(f"  output bitwise equal: {equal}", flush=True)

    # Kernel-count comparison for decode only (the competition regime).
    print(f"\n===== kernel family counts (decode, B={B}) =====", flush=True)
    x = torch.randn(B, 1, E, device=device)
    for layout, weight in (("interleaved", W), ("grouped", W_g)):
        def run(weight=weight, layout=layout):
            return forward(x, weight, layout, kv, Lp, R, H, D)
        with torch.inference_mode():
            counts = kernel_counts(run, device)
        print(f"  {layout:<12} {counts}", flush=True)


if __name__ == "__main__":
    main()
