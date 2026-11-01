#!/usr/bin/env python3
"""Micro-benchmark: interleaved vs grouped qkv layout, full attention-core path.

Runs the real projection -> split/heads -> RoPE -> KV cat -> SDPA(math) -> merge
pipeline at prefill and decode shapes for both layouts.

Only the layout differs between the two runs: the grouped run reorders the
projection weight rows so the split becomes a view, while the interleaved run
uses the upstream two-step _split_heads that materializes a copy.

What it reports, per layout and per stage:

  * device ms/call measured with CUDA events and no profiler attached;
  * peak allocated device memory for one call;
  * profiler event *occurrences* and cumulative device time for copy / cat /
    gemm / softmax / other.  Counting occurrences matters: a name-counting
    profile shows 1-3 copy entries either way while the copies themselves go
    from 648 to 0;
  * the top kernels by cumulative device time, so nothing hides in "other";
  * bitwise equality of the q/k/v tuple and of the merged output, with the
    first divergence reported instead of assumed away.

The GEMM is identical work in both layouts (the weight is a row permutation of
the same tensor), so any difference in `gemm` device time is noise or a
different repack, not a different amount of arithmetic.

Usage (on the DCU):
    python tools/bench_qkv_layout.py --device cuda:0
"""
import argparse
import collections
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


# --------------------------------------------------------------------------
# layout construction
# --------------------------------------------------------------------------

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
                    src = (group * 3 * (n_head // mp_num) * dim_head
                           + role * (n_head // mp_num) * dim_head + head * dim_head + d)
                    perm.append(src)
    return torch.tensor(perm, dtype=torch.long)


def split_heads_interleaved(qkv, n_head, dim_head, mp_num):
    """Upstream: 8 groups of [q v k], two-step reshape; second step copies."""
    local_dim = dim_head * n_head // mp_num
    qkv = qkv.reshape(qkv.shape[:-1] + (mp_num, -1))
    query, value, key = torch.split(qkv, local_dim, dim=-1)

    def heads(x):
        orig = x.shape
        x = x.reshape(orig[:-1] + (n_head // mp_num, dim_head))
        return x.reshape(orig[:-2] + (-1,) + x.shape[-1:])

    return heads(query), heads(value), heads(key)


def split_heads_grouped(qkv, n_head, dim_head):
    """Candidate: [q v k] blocks of 1536, one reshape that stays a view."""
    query, value, key = torch.split(qkv, n_head * dim_head, dim=-1)

    def heads(x):
        return x.reshape(x.shape[:-1] + (n_head, dim_head))

    return heads(query), heads(value), heads(key)


# --------------------------------------------------------------------------
# attention-core pieces (kept identical to the upstream math)
# --------------------------------------------------------------------------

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


def attention_inputs(x, weight, layout, kv=None, offset=0, rotary=48,
                     n_head=16, dim_head=96, mp_num=8):
    """Projection through to the exact (q, k, v) handed to SDPA."""
    qkv = x @ weight.t()
    if layout == "interleaved":
        q, v, k = split_heads_interleaved(qkv, n_head, dim_head, mp_num)
    else:
        q, v, k = split_heads_grouped(qkv, n_head, dim_head)

    # The table is indexed absolutely: apply_rotary slices [offset:offset+L],
    # so it needs offset + L rows or the decode slice (offset=prefill len)
    # comes back empty and the cat below sees mismatched last dims.
    sin, cos = fixed_pos_embedding(rotary, offset + x.shape[1], 0, x.device)
    q = rotary_cat(apply_rotary(q[..., :rotary], sin, cos, offset), q, rotary)
    k = rotary_cat(apply_rotary(k[..., :rotary], sin, cos, offset), k, rotary)

    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)

    if kv is not None:
        k = torch.cat((kv[0], k), dim=-2)
        v = torch.cat((kv[1], v), dim=-2)
    return q, k, v


def forward(x, weight, layout, kv=None, offset=0, rotary=48,
            n_head=16, dim_head=96, mp_num=8):
    """Full attention-core path for one sequence chunk; returns merged output."""
    q, k, v = attention_inputs(x, weight, layout, kv, offset, rotary,
                               n_head, dim_head, mp_num)
    q_len, k_len = q.shape[-2], k.shape[-2]
    causal = q_len == k_len and q_len > 1
    scale = 1.0 / (dim_head ** 0.5)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0,
                                             is_causal=causal, scale=scale)
    return merge_heads(out)


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------

def timeit(fn, warmup, iters, device):
    """Device ms/call from CUDA events; no profiler attached."""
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


def timeit_host(fn, warmup, iters, device):
    """Host wall-clock ms/call, synchronised before and after.

    This is a different quantity from timeit(): it includes CPU dispatch of
    every op, so it cannot be replaced by (or subtracted from) an event
    interval or a profiler total.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def peak_memory_mb(fn, device):
    """Peak allocated device memory for one call, in MiB."""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


BUCKET_RULES = (
    ("cat", ("cat",)),
    ("copy", ("copy", "memcpy")),
    ("softmax", ("softmax",)),
    ("gemm", ("gemm", "cijk", "blas")),
    ("elementwise", ("elementwise",)),
)


def bucket_of(name):
    n = name.lower()
    for label, needles in BUCKET_RULES:
        if any(k in n for k in needles):
            return label
    return "other"


def profile_breakdown(fn, device, iters=5):
    """Per-bucket occurrence count and cumulative device time, per call."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)

    stats = collections.defaultdict(lambda: {"count": 0, "us": 0.0})
    per_kernel = []
    total_us = 0.0
    total_count = 0
    for e in prof.key_averages():
        label = bucket_of(e.key)
        stats[label]["count"] += e.count
        stats[label]["us"] += e.self_device_time_total
        total_us += e.self_device_time_total
        total_count += e.count
        per_kernel.append((e.self_device_time_total, e.count, e.key))

    for s in stats.values():
        s["count"] /= iters
        s["us"] /= iters
    per_kernel.sort(key=lambda r: r[0], reverse=True)
    top = [(us / iters, cnt / iters, key) for us, cnt, key in per_kernel[:8]]
    return stats, top, total_us / iters, total_count / iters


def describe(name, t):
    return (f"    {name:<6} shape={tuple(t.shape)} stride={t.stride()} "
            f"contiguous={t.is_contiguous()}")


def compare(tag, a, b):
    """Report equality, the first mismatch and the largest error separately."""
    if torch.equal(a, b):
        print(f"  {tag}: bitwise equal", flush=True)
        return True
    diff = (a - b).abs()
    neq = a != b
    bad = int(neq.sum())
    first = int(neq.reshape(-1).nonzero()[0])
    worst = int(diff.reshape(-1).argmax())
    print(f"  {tag}: NOT equal -- {bad}/{a.numel()} elements differ, "
          f"max|d|={diff.max().item():.3e} at flat idx {worst}, "
          f"first mismatch at flat idx {first}", flush=True)
    return False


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
    parser.add_argument("--profile-iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    assert device.type == "cuda" and torch.cuda.is_available(), \
        "this benchmark needs the DCU (torch reports it as cuda)"
    torch.cuda.set_device(device)

    B, Lp, E = args.batch, args.prefill_seq, args.hidden
    H, D, R = args.heads, args.head_dim, args.rotary
    mp_num = 8
    torch.manual_seed(0)
    W = torch.randn(3 * E, E, device=device)
    perm = group_perm(H, D, mp_num).to(device)
    W_g = W[perm].contiguous()

    # Build the decode KV cache in the interleaved layout: both runs consume the
    # same cache, so KV cat cost is not part of the comparison.
    xp = torch.randn(B, Lp, E, device=device)
    with torch.inference_mode():
        qkv_p = xp @ W.t()
        _, v_p, k_p = split_heads_interleaved(qkv_p, H, D, mp_num)
        sin, cos = fixed_pos_embedding(R, Lp, 0, device)
        k_p = rotary_cat(apply_rotary(k_p[..., :R], sin, cos, 0), k_p, R)
        k_p = k_p.permute(0, 2, 1, 3).contiguous()
        v_p = v_p.permute(0, 2, 1, 3).contiguous()
    kv = (k_p, v_p)

    # The whole comparison rests on the permutation reproducing the upstream
    # column order; check it before timing anything.
    with torch.inference_mode():
        q_ref, k_ref, v_ref = attention_inputs(xp, W, "interleaved", None, 0, R, H, D, mp_num)
        q_new, k_new, v_new = attention_inputs(xp, W_g, "grouped", None, 0, R, H, D, mp_num)
    print("===== permutation check (projection -> heads -> RoPE) =====")
    same = all([compare("q", q_ref, q_new), compare("k", k_ref, k_new),
                compare("v", v_ref, v_new)])

    # Decode is a small-M GEMM (M=B*L=8).  Two runs of the same call were
    # bitwise equal, yet a permuted weight differed by 3e-04, so the spread is
    # not run-to-run nondeterminism: it depends on which buffer the GEMM reads.
    # The clone controls below decide whether the permutation or the address is
    # responsible before any cross-layout number is interpreted.
    print("\n===== decode numerics (B=%d, L=1) =====" % B, flush=True)
    xd = torch.randn(B, 1, E, device=device)
    # W.clone() holds identical values at a different address.  If a clone
    # already disagrees with W, the 3e-04 spread is an allocation artifact of
    # the GEMM and says nothing about the permutation.
    W_clone = W.clone()
    W_clone2 = W.clone()
    with torch.inference_mode():
        p1 = xd @ W.t()
        p2 = xd @ W.t()
        p3 = xd @ W.t()
        c1 = xd @ W_clone.t()
        c2 = xd @ W_clone2.t()
        g1 = xd @ W_g.t()
        g2 = xd @ W_g.t()
    compare("projection, interleaved run1 vs run2", p1, p2)
    compare("projection, interleaved run1 vs run3", p1, p3)
    compare("projection, same values re-allocated (clone1)", p1, c1)
    compare("projection, clone1 vs clone2", c1, c2)
    compare("projection, grouped run1 vs run2", g1, g2)
    compare("projection, permuted(interleaved) vs grouped", p1[..., perm], g1)

    with torch.inference_mode():
        qa, ka, va = attention_inputs(xd, W, "interleaved", kv, Lp, R, H, D, mp_num)
        qb, kb, vb = attention_inputs(xd, W_g, "grouped", kv, Lp, R, H, D, mp_num)
        qb2, kb2, vb2 = attention_inputs(xd, W_g, "grouped", kv, Lp, R, H, D, mp_num)
        outa = forward(xd, W, "interleaved", kv, Lp, R, H, D, mp_num)
        outa2 = forward(xd, W, "interleaved", kv, Lp, R, H, D, mp_num)
        outb = forward(xd, W_g, "grouped", kv, Lp, R, H, D, mp_num)
    compare("decode q, interleaved vs grouped", qa, qb)
    compare("decode k, interleaved vs grouped", ka, kb)
    compare("decode v, interleaved vs grouped", va, vb)
    compare("decode q, grouped run1 vs run2", qb, qb2)
    compare("decode out, interleaved run1 vs run2", outa, outa2)
    compare("decode out, interleaved vs grouped", outa, outb)

    for L, offset, causal_kv in ((Lp, 0, None), (1, Lp, kv)):
        label = "prefill" if causal_kv is None else "decode"
        print(f"\n===== {label} (B={B}, L={L}) =====", flush=True)
        x = torch.randn(B, L, E, device=device)
        results = {}
        for layout, weight in (("interleaved", W), ("grouped", W_g)):
            def run(weight=weight, layout=layout):
                return forward(x, weight, layout, causal_kv, offset, R, H, D, mp_num)

            with torch.inference_mode():
                out = run()
                ms = timeit(run, args.warmup, args.iters, device)
                host = timeit_host(run, args.warmup, args.iters, device)
                mib = peak_memory_mb(run, device)
                q, k, v = attention_inputs(x, weight, layout, causal_kv, offset, R, H, D, mp_num)
            results[layout] = out
            print(f"  {layout:<12} device={ms:.4f} ms/call  host={host:.4f} ms/call  "
                  f"peak={mib:.1f} MiB", flush=True)
            if label == "decode":
                print(describe("q", q), describe("k", k), describe("v", v), flush=True)

        if same:
            compare("merged output", results["interleaved"], results["grouped"])

        # Profiler pass: occurrences matter, not the number of distinct names.
        print(f"  --- kernel occurrences and device time per call ---", flush=True)
        for layout, weight in (("interleaved", W), ("grouped", W_g)):
            def run(weight=weight, layout=layout):
                return forward(x, weight, layout, causal_kv, offset, R, H, D, mp_num)

            with torch.inference_mode():
                stats, top, total_us, total_count = profile_breakdown(
                    run, device, args.profile_iters)
            parts = [f"{name}={stats[name]['count']:.0f}x/{stats[name]['us'] / 1000:.3f}ms"
                     for name in ("copy", "cat", "gemm", "softmax", "elementwise", "other")
                     if name in stats]
            print(f"  {layout:<12} " + "  ".join(parts)
                  + f"  | kernels={total_count:.0f} total={total_us / 1000:.3f}ms", flush=True)
            for us, cnt, key in top:
                print(f"      {us / 1000:>8.3f} ms  {cnt:>6.1f}x  {key[:88]}", flush=True)


if __name__ == "__main__":
    main()
