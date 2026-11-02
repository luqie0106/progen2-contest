"""Read the joined GEMM slice directly; round bias addition before unchanged GELU."""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _bias_gelu(X, BIAS, Y, N: tl.constexpr, WIDTH: tl.constexpr,
               ROW_STRIDE: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    column = i % WIDTH
    raw = tl.load(X + (i // WIDTH) * ROW_STRIDE + column, i < N, other=0)
    bias = tl.load(BIAS + column, i < N, other=0)
    x = raw + bias
    cubic = (x * x) * x
    inner = C * (x + 0.044715 * cubic)
    y = (0.5 * x) * (1.0 + libdevice.tanh(inner))
    tl.store(Y + i, y, i < N)


def bias_gelu(x, bias):
    # Decode only: the [B, 1, 4W] slice has a 7W batch stride and unit column stride.
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _bias_gelu[(triton.cdiv(x.numel(), 256),)](
        x, bias, y, x.numel(), x.shape[-1], x.stride(0),
        math.sqrt(2.0 / math.pi), 256, enable_fp_fusion=False)
    return y
