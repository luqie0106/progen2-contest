"""FP32 split-KV decode attention for two consecutive queries per (batch, head) sharing one K/V pass.

Query w (0 or 1) sits at position POS + w and sees keys [0, POS + w]. Grid, tiling, split ranges and
the per-query update are those of attention_split.kernel._split; query 0 only updates on tiles that
_split would visit for length POS + 1, so each query's arithmetic matches a single-query _split call
at its own length. K/V for both queries are loaded once per tile.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _split2(Q, K, V, POS, M, L, ACC, QB: tl.constexpr, QH: tl.constexpr, QW: tl.constexpr,
            KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr,
            VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr,
            HEADS: tl.constexpr, CAP: tl.constexpr, SCALE: tl.constexpr,
            TILE: tl.constexpr, SPLITS: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    b, h = bh // HEADS, bh % HEADS
    d = tl.arange(0, 128)
    offsets = tl.arange(0, TILE)
    length0 = tl.load(POS) + 1
    length1 = length0 + 1
    per = tl.cdiv(tl.cdiv(CAP, TILE), SPLITS)
    lo = s * per
    hi0 = tl.minimum(lo + per, tl.cdiv(length0, TILE))
    hi1 = tl.minimum(lo + per, tl.cdiv(length1, TILE))
    q0 = tl.load(Q + b*QB + h*QH + d, d < 96, 0)
    q1 = tl.load(Q + b*QB + h*QH + QW + d, d < 96, 0)
    m0 = tl.full((), float('-inf'), tl.float32)
    l0 = tl.full((), 0.0, tl.float32)
    a0 = tl.full((128,), 0.0, tl.float32)
    m1 = tl.full((), float('-inf'), tl.float32)
    l1 = tl.full((), 0.0, tl.float32)
    a1 = tl.full((128,), 0.0, tl.float32)
    for start in range(lo, hi1):
        t = start*TILE + offsets
        valid1 = (t < length1) & (t < CAP)
        mask = valid1[:, None] & (d[None, :] < 96)
        k = tl.load(K + b*KB + h*KH + t[:, None]*KT + d[None, :], mask, 0)
        values = tl.load(V + b*VB + h*VH + t[:, None]*VT + d[None, :], mask, 0)
        logits1 = tl.where(valid1, tl.sum(k*q1[None, :], 1)*SCALE, float('-inf'))
        new1 = tl.maximum(m1, tl.max(logits1, 0))
        c1 = tl.exp(m1-new1)
        w1 = tl.exp(logits1-new1)
        a1 = a1*c1 + tl.sum(w1[:, None]*values, 0)
        l1 = l1*c1 + tl.sum(w1, 0)
        m1 = new1
        valid0 = (t < length0) & (t < CAP)
        logits0 = tl.where(valid0, tl.sum(k*q0[None, :], 1)*SCALE, float('-inf'))
        new0 = tl.maximum(m0, tl.max(logits0, 0))
        c0 = tl.exp(m0-new0)
        w0 = tl.exp(logits0-new0)
        n_a0 = a0*c0 + tl.sum(w0[:, None]*values, 0)
        n_l0 = l0*c0 + tl.sum(w0, 0)
        active = start < hi0
        a0 = tl.where(active, n_a0, a0)
        l0 = tl.where(active, n_l0, l0)
        m0 = tl.where(active, new0, m0)
    slot0 = (bh*2)*SPLITS + s
    slot1 = (bh*2 + 1)*SPLITS + s
    tl.store(M + slot0, m0)
    tl.store(L + slot0, l0)
    tl.store(ACC + slot0*128 + d, a0)
    tl.store(M + slot1, m1)
    tl.store(L + slot1, l1)
    tl.store(ACC + slot1*128 + d, a1)


@triton.jit
def _combine2(M, L, ACC, O, OB: tl.constexpr, OW: tl.constexpr, OH: tl.constexpr,
              HEADS: tl.constexpr, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    bh, w = pid // 2, pid % 2
    b, h = bh // HEADS, bh % HEADS
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, 128)
    m = tl.load(M + pid*SPLITS + s)
    l = tl.load(L + pid*SPLITS + s)
    acc = tl.load(ACC + (pid*SPLITS + s)[:, None]*128 + d[None, :])
    top = tl.max(m, 0)
    weight = tl.where(m == float('-inf'), 0.0, tl.exp(m - top))
    numerator = tl.sum(weight[:, None]*acc, 0)
    denominator = tl.sum(weight*l, 0)
    tl.store(O + b*OB + w*OW + h*OH + d, numerator/denominator, d < 96)


def attention2(q, k, v, position, scale=1/math.sqrt(96), tile=64, splits=8):
    """q: [B, H, 2, 96] (unit last stride); k/v: [B, H, cap, 96]; returns contiguous [B, 2, H, 96]."""
    b, h, w, hd = q.shape
    if w != 2 or hd != 96 or q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        raise ValueError('attention2 expects two 96-wide queries and unit head strides; no fallback')
    out = torch.empty((b, 2, h, 96), device=q.device, dtype=torch.float32)
    m = torch.empty((b*h*2*splits,), device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((b*h*2*splits, 128), device=q.device, dtype=torch.float32)
    _split2[(b*h, splits)](q, k, v, position, m, l, acc, q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        h, k.shape[2], scale, tile, splits, num_warps=4, num_stages=1, enable_fp_fusion=False)
    _combine2[(b*h*2,)](m, l, acc, out, out.stride(0), out.stride(1), out.stride(2), h, splits,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return out
