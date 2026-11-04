"""FP16-stored weights, FP32 activations, FP32 IEEE dot accumulation.

Weights are converted once from the public FP32 checkpoint (round-to-nearest).
Each loaded FP16 weight is widened to FP32 before the IEEE dot; activations,
bias, accumulation and outputs stay FP32. Tiling mirrors the accepted FP32
kernels (Joined F168 and fc_out split-K4) so only the weight bytes change.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _joined(X, W, B, Q, Y, M: tl.constexpr, SX: tl.constexpr):
    tile = tl.program_id(0)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    cols = tile * 64 + tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for k in range(24):
        ks = k * 64 + kk
        a = tl.load(X + rows[:, None] * SX + ks[None, :], rows[:, None] < M, other=0)
        b = tl.load(W + cols[None, :] * 1536 + ks[:, None]).to(tl.float32)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    if tile < 72:
        tl.store(Q + rows[:, None] * 4608 + cols[None, :], acc, rows[:, None] < M)
    else:
        bias = tl.load(B + cols - 4608)
        tl.store(Y + rows[:, None] * 6144 + cols[None, :] - 4608,
                 acc + bias[None, :], rows[:, None] < M)


@triton.jit
def _fc_partial(X, W, P, M: tl.constexpr):
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for block in range(24):
        k = split * 1536 + block * 64 + kk
        x = tl.load(X + rows[:, None] * 6144 + k[None, :], rows[:, None] < M, other=0.)
        w = tl.load(W + cols[None, :] * 6144 + k[:, None]).to(tl.float32)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(P + (split * M + rows[:, None]) * 1536 + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _fc_finish(P, B, Y, M: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = M * 1536
    p0 = tl.load(P + i, i < size, other=0.)
    p1 = tl.load(P + size + i, i < size, other=0.)
    p2 = tl.load(P + 2 * size + i, i < size, other=0.)
    p3 = tl.load(P + 3 * size + i, i < size, other=0.)
    bias = tl.load(B + i % 1536, i < size, other=0.)
    tl.store(Y + i, ((p0 + p1) + (p2 + p3)) + bias, i < size)


def _check(x, weight, bias, k, n, bias_n):
    if (torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float32
            or weight.dtype != torch.float16 or bias.dtype != torch.float32
            or x.shape[1:] != (1, k) or x.shape[0] not in (4, 8) or x.stride(-1) != 1
            or weight.shape != (n, k) or not weight.is_contiguous()
            or bias.shape != (bias_n,) or not bias.is_contiguous()):
        raise ValueError('Requires inference-only FP32 B4/B8 activations with FP16 weights; no fallback')


def joined(x, weight, bias):
    _check(x, weight, bias, 1536, 10752, 6144)
    m = x.shape[0]
    q = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
    y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
    compiled = _joined[(168,)](x, weight, bias, q, y, m, x.stride(0),
                               num_warps=4, num_stages=1, enable_fp_fusion=False)
    return (q, y), compiled


def fc_out(x, weight, bias):
    _check(x, weight, bias, 6144, 1536, 1536)
    if not x.is_contiguous():
        raise ValueError('Requires contiguous fc_out input')
    m = x.shape[0]
    partial = torch.empty((4, m, 1536), device=x.device, dtype=torch.float32)
    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
    a = _fc_partial[(24, 4)](x, weight, partial, m, num_warps=4, num_stages=1, enable_fp_fusion=False)
    b = _fc_finish[(triton.cdiv(m * 1536, 256),)](partial, bias, y, m, 256,
                                                  num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y, (a, b)


@triton.jit
def _out_partial(X, W, P, M: tl.constexpr):
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for block in range(6):
        k = split * 384 + block * 64 + kk
        x = tl.load(X + rows[:, None] * 1536 + k[None, :], rows[:, None] < M, other=0.)
        w = tl.load(W + cols[None, :] * 1536 + k[:, None]).to(tl.float32)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(P + (split * M + rows[:, None]) * 1536 + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _out_finish(P, Y, M: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = M * 1536
    p0 = tl.load(P + i, i < size, other=0.)
    p1 = tl.load(P + size + i, i < size, other=0.)
    p2 = tl.load(P + 2 * size + i, i < size, other=0.)
    p3 = tl.load(P + 3 * size + i, i < size, other=0.)
    tl.store(Y + i, (p0 + p1) + (p2 + p3), i < size)


def out_proj(x, weight):
    """Bias-free attention out_proj [B,1,1536] with FP16-stored weight, split-K4."""
    if (torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float32
            or weight.dtype != torch.float16 or x.shape[1:] != (1, 1536)
            or x.shape[0] not in (4, 8) or not x.is_contiguous()
            or weight.shape != (1536, 1536) or not weight.is_contiguous()):
        raise ValueError('Requires inference-only contiguous FP32 B4/B8 out_proj with FP16 weight')
    m = x.shape[0]
    partial = torch.empty((4, m, 1536), device=x.device, dtype=torch.float32)
    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
    a = _out_partial[(24, 4)](x, weight, partial, m, num_warps=4, num_stages=1, enable_fp_fusion=False)
    b = _out_finish[(triton.cdiv(m * 1536, 256),)](partial, y, m, 256, num_warps=4, num_stages=1,
                                                   enable_fp_fusion=False)
    return y, (a, b)
