"""FP32 F168 with contiguous weight blocks for each K64 iteration."""
import torch
import triton
import triton.language as tl


def pack(weight):
    return weight.view(168, 64, 24, 64).permute(0, 2, 1, 3).contiguous()


@triton.jit
def _project_packed(X, W, B, Q, Y, M: tl.constexpr, SX: tl.constexpr):
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    nn = tl.arange(0, 64)
    tile = tl.program_id(0)
    cols = tile * 64 + nn
    acc = tl.zeros((16, 64), tl.float32)
    for k in range(24):
        ks = k * 64 + kk
        a = tl.load(X + rows[:, None] * SX + ks[None, :], rows[:, None] < M, other=0)
        b = tl.load(W + (tile * 24 + k) * 4096 + nn[None, :] * 64 + kk[:, None])
        acc = tl.dot(a, b, acc, input_precision='ieee')
    if tile < 72:
        tl.store(Q + rows[:, None] * 4608 + cols[None, :], acc, rows[:, None] < M)
    else:
        bias = tl.load(B + cols - 4608)
        value = acc + bias[None, :]
        tl.store(Y + rows[:, None] * 6144 + cols[None, :] - 4608, value, rows[:, None] < M)


def project(x, weight, bias):
    batch = x.shape[0]
    q = torch.empty((batch, 1, 4608), device=x.device, dtype=torch.float32)
    y = torch.empty((batch, 1, 6144), device=x.device, dtype=torch.float32)
    compiled = _project_packed[(168,)](x, weight, bias, q, y, batch, x.stride(0),
                                      num_warps=4, num_stages=1, enable_fp_fusion=False)
    return (q, y), compiled
