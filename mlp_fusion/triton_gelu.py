"""Same gelu_new formula, without substituting sigmoid/erf or enabling FMA."""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gelu(X, Y, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0)
    cubic = (x * x) * x
    inner = C * (x + 0.044715 * cubic)
    y = (0.5 * x) * (1.0 + libdevice.tanh(inner))
    tl.store(Y + i, y, i < N)


@torch.compiler.disable
def fused_gelu(x):
    y = torch.empty_like(x)
    if x.numel():
        _gelu[(triton.cdiv(x.numel(), 256),)](
            x, y, x.numel(), math.sqrt(2.0 / math.pi), 256,
            enable_fp_fusion=False)
    return y
