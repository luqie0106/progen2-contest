"""FP32 single-query attention prototype for the long static KV cache."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _decode(Q, K, V, POS, O, QB: tl.constexpr, QH: tl.constexpr,
            QD: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
            KT: tl.constexpr, KD: tl.constexpr, VB: tl.constexpr,
            VH: tl.constexpr, VT: tl.constexpr, VD: tl.constexpr,
            OB: tl.constexpr, OH: tl.constexpr, OD: tl.constexpr,
            HEADS: tl.constexpr, CAP: tl.constexpr, SCALE: tl.constexpr,
            TILE: tl.constexpr):
    bh = tl.program_id(0)
    b, h = bh // HEADS, bh % HEADS
    d = tl.arange(0, 128)
    offsets = tl.arange(0, TILE)
    length = tl.load(POS) + 1
    q = tl.load(Q + b*QB + h*QH + d*QD, d < 96, 0)
    maximum = tl.full((), float('-inf'), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    accumulator = tl.full((128,), 0.0, tl.float32)
    for start in range(0, tl.cdiv(length, TILE)):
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
    tl.store(O + b*OB + h*OH + d*OD, accumulator/denominator, d < 96)


def attention(q, k, v, position, scale=1/math.sqrt(96), tile=128):
    b, h, _, _ = q.shape
    out = torch.empty((b, h, 1, 96), device=q.device, dtype=q.dtype)
    compiled = _decode[(b*h,)](q, k, v, position, out,
        q.stride(0), q.stride(1), q.stride(3), *k.stride(), *v.stride(),
        out.stride(0), out.stride(1), out.stride(3), h, k.shape[2], scale, tile,
        num_warps=8, num_stages=1, enable_fp_fusion=False)
    return out, compiled
