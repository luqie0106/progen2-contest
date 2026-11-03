"""Experimental single-CTA FP32 decode attention; not wired into inference."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attention(Q, K, V, MASK, O,
               QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
               KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr, KD: tl.constexpr,
               VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr, VD: tl.constexpr,
               MS: tl.constexpr, OB: tl.constexpr, OH: tl.constexpr, OD: tl.constexpr,
               HEADS: tl.constexpr, CAP: tl.constexpr, SCALE: tl.constexpr,
               N: tl.constexpr):
    bh = tl.program_id(0)
    b, h = bh // HEADS, bh % HEADS
    t = tl.arange(0, N)
    d = tl.arange(0, 128)
    visible = tl.load(MASK + t * MS, t < CAP, other=0)
    q = tl.load(Q + b*QB + h*QH + d*QD, d < 96, other=0)
    k = tl.load(K + b*KB + h*KH + t[:, None]*KT + d[None, :]*KD,
                (t[:, None] < CAP) & (d[None, :] < 96), other=0)
    logits = tl.sum(k * q[None, :], axis=1) * SCALE
    # Math SDPA adds a 0/-inf bias; preserve NaN propagation on masked entries.
    logits = logits + tl.where(visible & (t < CAP), 0.0, float('-inf'))
    maximum = tl.max(logits, axis=0)
    any_visible = tl.sum(tl.cast(visible & (t < CAP), tl.int32), axis=0) > 0
    # Fully masked rows follow math SDPA's zero-output convention.
    shifted = logits - tl.where(any_visible, maximum, 0.0)
    weights = tl.exp(shifted)
    denom = tl.sum(weights, axis=0)
    weights = weights / tl.where(any_visible, denom, 1.0)
    v = tl.load(V + b*VB + h*VH + t[:, None]*VT + d[None, :]*VD,
                (t[:, None] < CAP) & (d[None, :] < 96), other=0)
    result = tl.sum(weights[:, None] * v, axis=0)
    tl.store(O + b*OB + h*OH + d*OD, result, d < 96)


def attention(q, k, v, visible, out=None, scale=1 / math.sqrt(96)):
    """Q [B,H,1,96], K/V [B,H,capacity,96], bool mask [capacity]."""
    b, h, _, _ = q.shape
    if out is None:
        out = torch.empty((b, h, 1, 96), dtype=q.dtype, device=q.device)
    _attention[(b*h,)](q, k, v, visible, out,
        q.stride(0), q.stride(1), q.stride(3), *k.stride(), *v.stride(),
        visible.stride(0), out.stride(0), out.stride(1), out.stride(3),
        h, k.shape[2], scale, triton.next_power_of_2(k.shape[2]),
        num_warps=8, num_stages=1, enable_fp_fusion=False)
    return out
