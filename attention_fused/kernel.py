"""Split-KV decode attention with the combine folded into the split kernel (one launch).

Same split body and combine body as attention_split.kernel; each (b, h, split) program writes its
partials, then a per-(b, h) atomic counter elects the last-arriving split program, which runs the
combine and resets the counter. Counters are a persistent zeroed int32 buffer owned by the caller.
Expected bitwise equal to the two-launch version (identical arithmetic); the probe checks it.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _split_combine(Q, K, V, POS, M, L, ACC, CNT, O,
                   QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
                   KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr, KD: tl.constexpr,
                   VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr, VD: tl.constexpr,
                   OB: tl.constexpr, OH: tl.constexpr, OD: tl.constexpr,
                   HEADS: tl.constexpr, CAP: tl.constexpr, SCALE: tl.constexpr,
                   TILE: tl.constexpr, SPLITS: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    b, h = bh // HEADS, bh % HEADS
    d = tl.arange(0, 128)
    offsets = tl.arange(0, TILE)
    length = tl.load(POS) + 1
    per = tl.cdiv(tl.cdiv(CAP, TILE), SPLITS)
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
    tl.debug_barrier()
    arrived = tl.atomic_add(CNT + bh, 1, sem='acq_rel')
    if arrived == SPLITS - 1:
        ss = tl.arange(0, SPLITS)
        m = tl.load(M + bh*SPLITS + ss, cache_modifier='.cg')
        l = tl.load(L + bh*SPLITS + ss, cache_modifier='.cg')
        acc = tl.load(ACC + (bh*SPLITS + ss)[:, None]*128 + d[None, :], cache_modifier='.cg')
        top = tl.max(m, 0)
        weight = tl.where(m == float('-inf'), 0.0, tl.exp(m - top))
        numerator = tl.sum(weight[:, None]*acc, 0)
        denom = tl.sum(weight*l, 0)
        tl.store(O + b*OB + h*OH + d*OD, numerator/denom, d < 96)
        tl.store(CNT + bh, 0)


def attention(q, k, v, position, counter, scale=1/math.sqrt(96), tile=64, splits=4):
    b, h, _, _ = q.shape
    if counter.dtype != torch.int32 or counter.numel() < b*h or not counter.is_contiguous():
        raise ValueError('Fused split attention needs a contiguous int32 counter of B*H; no fallback')
    out = torch.empty((b, h, 1, 96), device=q.device, dtype=q.dtype)
    m = torch.empty((b*h*splits,), device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((b*h*splits, 128), device=q.device, dtype=torch.float32)
    kernel = _split_combine[(b*h, splits)](q, k, v, position, m, l, acc, counter, out,
        q.stride(0), q.stride(1), q.stride(3), *k.stride(), *v.stride(),
        out.stride(0), out.stride(1), out.stride(3),
        h, k.shape[2], scale, tile, splits, num_warps=4, num_stages=1, enable_fp_fusion=False)
    return out, kernel
