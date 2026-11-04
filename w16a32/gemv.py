"""Candidate FP16-weight GEMV without tl.dot: coalesced K loads, FP32 FMA.

Each program reads a [BLOCK_N, BLOCK_K] FP16 weight tile contiguous along K,
widens it to FP32 and accumulates x[m,k]*w[n,k] elementwise in FP32. The lane
accumulator is reduced once at the end with a fixed tl.sum order. Split-K
partials are combined in a fixed pairwise order. No low-precision arithmetic.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(X, W, P, SX: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
             N: tl.constexpr, K: tl.constexpr, KSPLIT: tl.constexpr,
             BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    rows = tl.arange(0, MP)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((MP, BLOCK_N, BLOCK_K), tl.float32)
    for block in range(KSPLIT // BLOCK_K):
        k = split * KSPLIT + block * BLOCK_K + kk
        w = tl.load(W + cols[:, None] * K + k[None, :]).to(tl.float32)
        x = tl.load(X + rows[:, None] * SX + k[None, :], rows[:, None] < M, other=0.)
        acc += x[:, None, :] * w[None, :, :]
    out = tl.sum(acc, axis=2)
    tl.store(P + (split * M + rows[:, None]) * N + cols[None, :], out, rows[:, None] < M)


@triton.jit
def _finish(P, B, Y, M: tl.constexpr, N: tl.constexpr, SPLITS: tl.constexpr,
            BIAS_START: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = M * N
    live = i < size
    v = tl.load(P + i, live, other=0.)
    if SPLITS == 2:
        v = v + tl.load(P + size + i, live, other=0.)
    if SPLITS == 4:
        v = (v + tl.load(P + size + i, live, other=0.)) + (
            tl.load(P + 2 * size + i, live, other=0.) + tl.load(P + 3 * size + i, live, other=0.))
    col = i % N
    biased = col >= BIAS_START
    bias = tl.load(B + col - BIAS_START, live & biased, other=0.)
    tl.store(Y + i, tl.where(biased, v + bias, v), live)


def gemv(x, weight, bias, bias_start, splits, block_n, block_k):
    """FP32 [M, N] = x @ weight.T (+ bias on columns >= bias_start)."""
    m, k = x.shape[0], x.shape[-1]
    n = weight.shape[0]
    if (x.dtype != torch.float32 or weight.dtype != torch.float16 or bias.dtype != torch.float32
            or not weight.is_contiguous() or x.stride(-1) != 1 or m not in (4, 8)
            or n % block_n or k % (splits * block_k) or splits not in (1, 2, 4)):
        raise ValueError('Unsupported W16A32 GEMV configuration')
    partial = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
    y = torch.empty((m, n), device=x.device, dtype=torch.float32)
    a = _partial[(n // block_n, splits)](
        x, weight, partial, x.stride(0), m, m, n, k, k // splits,
        block_n, block_k, num_warps=4, num_stages=1, enable_fp_fusion=False)
    b = _finish[(triton.cdiv(m * n, 256),)](
        partial, bias, y, m, n, splits, bias_start, 256,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y, (a, b)
