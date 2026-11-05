"""FP32 split-KV single-query decode attention (flash-decoding) for the static KV cache.

Grid (B*H, SPLITS): split s covers a contiguous range of TILE-row KV tiles clipped to the
device-side length (POS + 1), writing its running max, denominator and unnormalised output.
A second kernel combines the SPLITS partials per (b, h). Same exp/scale formula as
long_kv_attention._decode; the summation order differs, so only the full Token gate decides.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _split(Q, K, V, POS, M, L, ACC, QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
           KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr, KD: tl.constexpr,
           VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr, VD: tl.constexpr,
           HEADS: tl.constexpr, CAP: tl.constexpr, SCALE: tl.constexpr,
           TILE: tl.constexpr, SPLITS: tl.constexpr, DYNAMIC: tl.constexpr = False):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    b, h = bh // HEADS, bh % HEADS
    d = tl.arange(0, 128)
    offsets = tl.arange(0, TILE)
    length = tl.load(POS) + 1
    # DYNAMIC balances the live tiles (device length) instead of the static capacity across splits.
    per = tl.cdiv(tl.cdiv(length, TILE), SPLITS) if DYNAMIC else tl.cdiv(tl.cdiv(CAP, TILE), SPLITS)
    lo = s * per
    hi = tl.minimum(lo + per, tl.cdiv(length, TILE))
    q = tl.load(Q + b*QB + h*QH + d*QD, d < 96, 0)
    maximum = tl.full((), float('-inf'), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    accumulator = tl.full((128,), 0.0, tl.float32)
    for start in range(lo, hi):
        t = start*TILE + offsets
        valid = (t < length) & (t < CAP)
        mask = valid[:, None] & (d[None, :] < 96)
        k = tl.load(K + b*KB + h*KH + t[:, None]*KT + d[None, :]*KD, mask, 0)
        logits = tl.where(valid, tl.sum(k*q[None, :], 1)*SCALE, float('-inf'))
        new_max = tl.maximum(maximum, tl.max(logits, 0))
        correction = tl.exp(maximum-new_max)
        weights = tl.exp(logits-new_max)
        values = tl.load(V + b*VB + h*VH + t[:, None]*VT + d[None, :]*VD, mask, 0)
        accumulator = accumulator*correction + tl.sum(weights[:, None]*values, 0)
        denominator = denominator*correction + tl.sum(weights, 0)
        maximum = new_max
    slot = bh*SPLITS + s
    tl.store(M + slot, maximum)
    tl.store(L + slot, denominator)
    tl.store(ACC + slot*128 + d, accumulator)


@triton.jit
def _combine(M, L, ACC, O, OB: tl.constexpr, OH: tl.constexpr, OD: tl.constexpr,
             HEADS: tl.constexpr, SPLITS: tl.constexpr):
    bh = tl.program_id(0)
    b, h = bh // HEADS, bh % HEADS
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, 128)
    m = tl.load(M + bh*SPLITS + s)
    l = tl.load(L + bh*SPLITS + s)
    acc = tl.load(ACC + (bh*SPLITS + s)[:, None]*128 + d[None, :])
    top = tl.max(m, 0)
    # Empty splits carry m = -inf and l = 0; their weight is exp(-inf) = 0.
    weight = tl.where(m == float('-inf'), 0.0, tl.exp(m - top))
    numerator = tl.sum(weight[:, None]*acc, 0)
    denominator = tl.sum(weight*l, 0)
    tl.store(O + b*OB + h*OH + d*OD, numerator/denominator, d < 96)


def attention(q, k, v, position, scale=1/math.sqrt(96), tile=64, splits=4, dynamic=False):
    b, h, _, _ = q.shape
    out = torch.empty((b, h, 1, 96), device=q.device, dtype=q.dtype)
    m = torch.empty((b*h*splits,), device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((b*h*splits, 128), device=q.device, dtype=torch.float32)
    first = _split[(b*h, splits)](q, k, v, position, m, l, acc,
        q.stride(0), q.stride(1), q.stride(3), *k.stride(), *v.stride(),
        h, k.shape[2], scale, tile, splits, dynamic, num_warps=4, num_stages=1, enable_fp_fusion=False)
    second = _combine[(b*h,)](m, l, acc, out, out.stride(0), out.stride(1), out.stride(3), h, splits,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return out, (first, second)
