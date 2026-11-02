"""Experimental ordered FP32 adds. Target artifacts and bit patterns must pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def _double_add(A, M, X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < N, other=0)
    m = tl.load(M + i, i < N, other=0)
    x = tl.load(X + i, i < N, other=0)
    t = a + m
    y = t + x
    tl.store(Y + i, y, i < N)


@triton.jit
def _add_right_nan(left, right):
    rounded = left + right
    right_bits = tl.cast(right, tl.uint32, bitcast=True)
    is_nan = (right_bits & 0x7fffffff) > 0x7f800000
    quiet_right = right_bits | 0x00400000
    rounded_bits = tl.cast(rounded, tl.uint32, bitcast=True)
    return tl.cast(tl.where(is_nan, quiet_right, rounded_bits), tl.float32, bitcast=True)


@triton.jit
def _double_add_right_nan(A, M, X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < N, other=0)
    m = tl.load(M + i, i < N, other=0)
    x = tl.load(X + i, i < N, other=0)
    t = _add_right_nan(a, m)
    y = _add_right_nan(t, x)
    tl.store(Y + i, y, i < N)


def launch(a, m, x, variant='original'):
    """Return (new contiguous output, compiled handle); reject unsupported inputs."""
    for v in (a, m, x):
        if v.dtype != torch.float32 or v.device.type != 'cuda' or torch.version.hip is None:
            raise ValueError('Requires FP32 HIP tensors')
        if v.shape != a.shape or v.device != a.device or not v.is_contiguous():
            raise ValueError('Requires equal shapes/devices and contiguous tensors')
        if v.requires_grad:
            raise ValueError('Inference only')
    if a.ndim != 3 or a.shape[-1] != 1536 or a.numel() == 0:
        raise ValueError('Expected nonempty [B,S,1536]')
    kernels = {'original': _double_add, 'nan-right': _double_add_right_nan}
    if variant not in kernels:
        raise ValueError('Unknown double-Add variant')
    y = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    with torch.cuda.device(a.device):
        compiled = kernels[variant][(triton.cdiv(a.numel(), 256),)](
            a, m, x, y, a.numel(), 256, num_warps=4, num_stages=1,
            enable_fp_fusion=False, allow_flush_denorm=False, reorder_instr=0)
    return y, compiled
