"""Device-position adapter; reuse the existing joint-QK FP32 arithmetic body."""
import torch
import triton
import triton.language as tl
from qk_joint_rope.kernel import _qk_joint_rotary_kernel


@triton.jit
def _device_position_rotary(
    K, Q, SIN, COS, OUT_K, OUT_Q, POSITION,
    KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QW: tl.constexpr,
    SS: tl.constexpr, SR: tl.constexpr, CS: tl.constexpr, CR: tl.constexpr,
    BATCH: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    ROTARY: tl.constexpr, BLOCK: tl.constexpr,
):
    offset = tl.load(POSITION)
    _qk_joint_rotary_kernel(
        K, Q, SIN, COS, OUT_K, OUT_Q, KB, KS, KH, KW, QB, QS, QH, QW,
        SS, SR, CS, CR, BATCH, 1, HEADS, WIDTH, HEADS, WIDTH, ROTARY, offset, BLOCK)


@torch.compiler.disable
def apply_joint_position(query, key, sin, cos, position):
    # Layout/device/precision and request bounds are checked at preparation.
    # No item(), host position, table growth, autotuning or CPU sync in this path.
    out_key = torch.empty(key.shape, dtype=torch.float32, device=key.device)
    out_query = torch.empty(query.shape, dtype=torch.float32, device=query.device)
    block = 256
    grid = (triton.cdiv(key.numel(), block), 2)
    _device_position_rotary[grid](
        key, query, sin, cos, out_key, out_query, position,
        *key.stride(), *query.stride(), *sin.stride(), *cos.stride(),
        key.shape[0], key.shape[2], key.shape[3], sin.shape[1], block,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
        allow_flush_denorm=False, reorder_instr=0)
    return out_query, out_key
