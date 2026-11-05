"""Verifier RoPE + KV scatter in one Triton launch (replaces rotate() x2, transposes and two scatters).

Inputs are the Joined Q/V/K slices [B, W, H, 96] (any strides), per-(row, query) absolute positions
and the row KV caches [B, H, cap, 96]. For d < ROT: out = x*cos + partner*sin with partner =
(-x[d+1] for even d, x[d-1] for odd d), two separately rounded products and one rounded add
(enable_fp_fusion=False), as in batched._verify_rows.rotate. q is written rotated to a contiguous
[B, W, H, 96] buffer and returned as its [B, H, W, 96] transpose (same layout as rotate(q).transpose);
rotated k and raw v are written to the caches at their absolute positions.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _verify_rope(Q, K, V, ABS, SIN, COS, OQ, CK, CV,
                 QB, QW, QH, KB, KW, KH, VB, VW, VH,
                 OB, OH, OW, CB, CH, CS, SS, TS,
                 WIDTH: tl.constexpr, HEADS: tl.constexpr, MAXP: tl.constexpr, ROT: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (WIDTH * HEADS)
    w = pid // HEADS % WIDTH
    h = pid % HEADS
    d = tl.arange(0, 128)
    valid = d < 96
    rot = d < ROT
    even = (d % 2) == 0
    partner = tl.where(even, d + 1, d - 1)
    position = tl.load(ABS + b * WIDTH + w)
    table = tl.minimum(position, MAXP - 1)
    s = tl.load(SIN + table * SS + d, rot, 0.0)
    c = tl.load(COS + table * TS + d, rot, 0.0)
    qbase = Q + b * QB + w * QW + h * QH
    kbase = K + b * KB + w * KW + h * KH
    qx = tl.load(qbase + d, valid, 0.0)
    qp = tl.load(qbase + partner, rot, 0.0)
    kx = tl.load(kbase + d, valid, 0.0)
    kp = tl.load(kbase + partner, rot, 0.0)
    qp = tl.where(even, -qp, qp)
    kp = tl.where(even, -kp, kp)
    qr = tl.where(rot, qx * c + qp * s, qx)
    kr = tl.where(rot, kx * c + kp * s, kx)
    tl.store(OQ + b * OB + h * OH + w * OW + d, qr, valid)
    dst = b * CB + h * CH + position * CS + d
    tl.store(CK + dst, kr, valid)
    v = tl.load(V + b * VB + w * VW + h * VH + d, valid, 0.0)
    tl.store(CV + dst, v, valid)


def verify_rope(q, k, v, absolute, sin, cos, max_len, cache_k, cache_v):
    """q/k/v: [B, W, H, 96] views; absolute: [B, W] long; returns rotated q as a [B, H, W, 96] view."""
    b, width, heads, hd = q.shape
    rot = sin.shape[1]
    if (hd != 96 or rot % 2 or rot > 96 or q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1
            or not (sin.is_contiguous() and cos.is_contiguous()) or cache_k.stride() != cache_v.stride()
            or cache_k.stride(3) != 1 or not absolute.is_contiguous() or absolute.dtype != torch.long):
        raise ValueError('Unsupported verifier RoPE layout; no fallback')
    out = torch.empty((b, width, heads, 96), device=q.device, dtype=torch.float32)
    _verify_rope[(b * width * heads,)](
        q, k, v, absolute, sin, cos, out, cache_k, cache_v,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(2), out.stride(1),
        cache_k.stride(0), cache_k.stride(1), cache_k.stride(2), sin.stride(0), cos.stride(0),
        width, heads, max_len, rot, num_warps=1, num_stages=1, enable_fp_fusion=False)
    return out.transpose(1, 2)
