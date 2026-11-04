"""B4 FP32 Joined projection with 336 independent 32-column tiles."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project_n32(X, W, B, Q, Y, SX: tl.constexpr):
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    tile = tl.program_id(0)
    cols = tile * 32 + tl.arange(0, 32)
    acc = tl.zeros((16, 32), tl.float32)
    for k in range(24):
        ks = k * 64 + kk
        a = tl.load(X + rows[:, None] * SX + ks[None, :], rows[:, None] < 4, other=0)
        b = tl.load(W + cols[None, :] * 1536 + ks[:, None])
        acc = tl.dot(a, b, acc, input_precision='ieee')
    if tile < 144:
        tl.store(Q + rows[:, None] * 4608 + cols[None, :], acc, rows[:, None] < 4)
    else:
        bias = tl.load(B + cols - 4608)
        tl.store(Y + rows[:, None] * 6144 + cols[None, :] - 4608,
                 acc + bias[None, :], rows[:, None] < 4)


def project(x, weight, bias):
    if (x.dtype != torch.float32 or weight.dtype != torch.float32 or bias.dtype != torch.float32
            or x.shape != (4, 1, 1536) or x.stride(-1) != 1
            or weight.shape != (10752, 1536) or not weight.is_contiguous()
            or bias.shape != (6144,) or not bias.is_contiguous()):
        raise ValueError('Expected B4 FP32 Joined input and existing weights/bias')
    q = torch.empty((4, 1, 4608), device=x.device, dtype=torch.float32)
    y = torch.empty((4, 1, 6144), device=x.device, dtype=torch.float32)
    compiled = _project_n32[(336,)](x, weight, bias, q, y, x.stride(0),
                                   num_warps=4, num_stages=1, enable_fp_fusion=False)
    return (q, y), compiled
