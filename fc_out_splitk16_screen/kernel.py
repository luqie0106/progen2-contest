"""FP32 fc_out with sixteen disjoint K partitions and deterministic reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(X, W, P, M: tl.constexpr):
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for block in range(6):
        k = split * 384 + block * 64 + kk
        x = tl.load(X + rows[:, None] * 6144 + k[None, :], rows[:, None] < M, other=0.)
        w = tl.load(W + cols[None, :] * 6144 + k[:, None])
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(P + (split * M + rows[:, None]) * 1536 + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _finish(P, B, Y, M: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = M * 1536
    p0 = tl.load(P + i, i < size, other=0.)
    p1 = tl.load(P + size + i, i < size, other=0.)
    p2 = tl.load(P + 2 * size + i, i < size, other=0.)
    p3 = tl.load(P + 3 * size + i, i < size, other=0.)
    p4 = tl.load(P + 4 * size + i, i < size, other=0.)
    p5 = tl.load(P + 5 * size + i, i < size, other=0.)
    p6 = tl.load(P + 6 * size + i, i < size, other=0.)
    p7 = tl.load(P + 7 * size + i, i < size, other=0.)
    p8 = tl.load(P + 8 * size + i, i < size, other=0.)
    p9 = tl.load(P + 9 * size + i, i < size, other=0.)
    p10 = tl.load(P + 10 * size + i, i < size, other=0.)
    p11 = tl.load(P + 11 * size + i, i < size, other=0.)
    p12 = tl.load(P + 12 * size + i, i < size, other=0.)
    p13 = tl.load(P + 13 * size + i, i < size, other=0.)
    p14 = tl.load(P + 14 * size + i, i < size, other=0.)
    p15 = tl.load(P + 15 * size + i, i < size, other=0.)
    bias = tl.load(B + i % 1536, i < size, other=0.)
    a = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
    b = ((p8 + p9) + (p10 + p11)) + ((p12 + p13) + (p14 + p15))
    value = (a + b) + bias
    tl.store(Y + i, value, i < size)


def project(x, weight, bias):
    if (torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float32
            or weight.dtype != torch.float32 or bias.dtype != torch.float32
            or weight.device != x.device or bias.device != x.device
            or x.shape[1:] != (1, 6144) or x.shape[0] not in (4, 8) or not x.is_contiguous()
            or weight.shape != (1536, 6144) or not weight.is_contiguous()
            or bias.shape != (1536,) or not bias.is_contiguous()):
        raise ValueError('Requires inference-only contiguous FP32 fc_out B4/B8 on one device')
    m = x.shape[0]
    partial = torch.empty((16, m, 1536), device=x.device, dtype=torch.float32)
    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
    a = _partial[(24, 16)](x, weight, partial, m, num_warps=4, num_stages=1, enable_fp_fusion=False)
    b = _finish[(triton.cdiv(m * 1536, 256),)](partial, bias, y, m, 256, num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y, (a, b)
