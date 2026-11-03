"""One launch, two uniform regions; reuse the validated FP32 arithmetic body."""
import torch
import triton
import triton.language as tl
from attention_rope_layout.kernel import _rotary_kernel


@triton.jit
def _qk_joint_rotary_kernel(
    K, Q, SIN, COS, OUT_K, OUT_Q,
    KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QW: tl.constexpr,
    SS: tl.constexpr, SR: tl.constexpr, CS: tl.constexpr, CR: tl.constexpr,
    BATCH: tl.constexpr, SEQUENCE: tl.constexpr,
    K_HEADS: tl.constexpr, K_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr, Q_WIDTH: tl.constexpr,
    ROTARY: tl.constexpr, OFFSET, BLOCK: tl.constexpr,
):
    # program_id(1) is uniform within a CTA. Excess blocks on the smaller
    # region are masked by the original body, including all pointer accesses.
    if tl.program_id(1) == 0:
        _rotary_kernel(K, SIN, COS, OUT_K, KB, KS, KH, KW, SS, SR, CS, CR,
                       BATCH, SEQUENCE, K_HEADS, ROTARY, K_WIDTH, OFFSET, BLOCK)
    else:
        _rotary_kernel(Q, SIN, COS, OUT_Q, QB, QS, QH, QW, SS, SR, CS, CR,
                       BATCH, SEQUENCE, Q_HEADS, ROTARY, Q_WIDTH, OFFSET, BLOCK)


def launch_joint(query, key, sin, cos, offset):
    # Preserve two distinct fresh storages and the old K-then-Q allocation order.
    # torch pointers already include each input view's storage_offset.
    out_key = torch.empty(key.shape, dtype=torch.float32, device=key.device)
    out_query = torch.empty(query.shape, dtype=torch.float32, device=query.device)
    block = 256
    grid = (max(triton.cdiv(key.numel(), block), triton.cdiv(query.numel(), block)), 2)
    options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
                   allow_flush_denorm=False, reorder_instr=0)
    args = (key, query, sin, cos, out_key, out_query, *key.stride(), *query.stride(),
            *sin.stride(), *cos.stride(), key.shape[0], key.shape[1],
            key.shape[2], key.shape[3], query.shape[2], query.shape[3],
            sin.shape[1], int(offset), block)
    with torch.cuda.device(key.device):
        compiled = _qk_joint_rotary_kernel[grid](*args, **options)
    return (out_query, out_key), compiled
