"""Full-head output: unchanged FP32 rotation plus a bit-preserving pass-through."""
import triton
import triton.language as tl


@triton.jit
def _rotary_kernel(
    x_ptr,
    sin_ptr,
    cos_ptr,
    out_ptr,
    batch_stride: tl.constexpr,
    sequence_stride: tl.constexpr,
    head_stride: tl.constexpr,
    rotary_stride: tl.constexpr,
    sin_sequence_stride: tl.constexpr,
    sin_rotary_stride: tl.constexpr,
    cos_sequence_stride: tl.constexpr,
    cos_rotary_stride: tl.constexpr,
    BATCH: tl.constexpr,
    SEQUENCE: tl.constexpr,
    HEADS: tl.constexpr,
    ROTARY: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET,
    BLOCK: tl.constexpr,
):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < BATCH * SEQUENCE * HEADS * WIDTH

    rotary = linear % WIDTH
    heads = linear // WIDTH % HEADS
    sequence = linear // (WIDTH * HEADS) % SEQUENCE
    batch = linear // (WIDTH * HEADS * SEQUENCE)

    input_offset = (batch * batch_stride + sequence * sequence_stride
                    + heads * head_stride + rotary * rotary_stride)
    partner_rotary = rotary ^ 1
    partner_offset = (batch * batch_stride + sequence * sequence_stride
                      + heads * head_stride + partner_rotary * rotary_stride)
    # OFFSET stays a runtime scalar so decode tokens reuse the compiled kernel.
    position = OFFSET + sequence

    value = tl.load(x_ptr + input_offset, mask, 0.0)
    partner = tl.load(x_ptr + partner_offset, mask & (rotary < ROTARY), 0.0)
    rotation_mask = mask & (rotary < ROTARY)
    sin_value = tl.load(sin_ptr + position * sin_sequence_stride
                        + rotary * sin_rotary_stride, rotation_mask, 0.0)
    cos_value = tl.load(cos_ptr + position * cos_sequence_stride
                        + rotary * cos_rotary_stride, rotation_mask, 0.0)

    even = (rotary & 1) == 0
    # Flip the IEEE-754 sign bit, including +0/-0, without a floating subtract.
    # Use a lane-dependent integer mask to keep the sign selection in integer space.
    partner_bits = tl.cast(partner, tl.uint32, bitcast=True)
    sign_mask = tl.cast(tl.where(even, 0x80000000, 0), tl.uint32)
    rotated = tl.cast(partner_bits ^ sign_mask, tl.float32, bitcast=True)

    # Keep the source arithmetic in upstream order: two separately rounded
    # FP32 products, followed by their FP32 sum. Launch options also disable
    # floating-point contraction; emitted code still requires target inspection.
    x_cos = value * cos_value
    rotated_sin = rotated * sin_value
    result = x_cos + rotated_sin
    tl.store(out_ptr + linear, tl.where(rotary < ROTARY, result, value), mask)


def launch_rotary(x, sin, cos, offset):
    """Launch the no-autotune rotary kernel; return its artifact handle."""
    import torch

    output = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    batch, sequence, heads, width = x.shape
    rotary = sin.shape[-1]
    block = 256
    grid = (triton.cdiv(x.numel(), block),)
    options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
                   allow_flush_denorm=False, reorder_instr=0)
    arguments = (x, sin, cos, output, *x.stride(), *sin.stride(),
                 *cos.stride(), batch, sequence, heads, rotary, width,
                 int(offset), block)
    with torch.cuda.device(x.device):
        compiled_kernel = _rotary_kernel[grid](*arguments, **options)
    return output, compiled_kernel
