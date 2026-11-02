"""Joint RoPE with direct K/V cache stores; unchanged separately rounded FP32 math."""
import torch
import triton
import triton.language as tl
from attention_rope_layout.kernel import _rotary_kernel


@triton.jit
def _rope_cache(K, Q, V, SIN, COS, CACHE_K, CACHE_V, OUT_Q, POSITION,
                KB: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QW: tl.constexpr,
                VB: tl.constexpr, VH: tl.constexpr, VW: tl.constexpr,
                CB: tl.constexpr, CH: tl.constexpr, CS: tl.constexpr, CW: tl.constexpr,
                SS: tl.constexpr, SR: tl.constexpr, TS: tl.constexpr, TR: tl.constexpr,
                BATCH: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
                ROTARY: tl.constexpr, BLOCK: tl.constexpr):
    position = tl.load(POSITION)
    if tl.program_id(1) == 1:
        _rotary_kernel(Q, SIN, COS, OUT_Q, QB, QS, QH, QW, SS, SR, TS, TR,
                       BATCH, 1, HEADS, ROTARY, WIDTH, position, BLOCK)
    else:
        linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = linear < BATCH * HEADS * WIDTH
        rotary = linear % WIDTH
        head = linear // WIDTH % HEADS
        batch = linear // (WIDTH * HEADS)
        source = batch * KB + head * KH + rotary * KW
        partner_source = batch * KB + head * KH + (rotary ^ 1) * KW
        value = tl.load(K + source, mask, 0.0)
        partner = tl.load(K + partner_source, mask & (rotary < ROTARY), 0.0)
        rotation_mask = mask & (rotary < ROTARY)
        sin_value = tl.load(SIN + position * SS + rotary * SR, rotation_mask, 0.0)
        cos_value = tl.load(COS + position * TS + rotary * TR, rotation_mask, 0.0)
        partner_bits = tl.cast(partner, tl.uint32, bitcast=True)
        sign_mask = tl.cast(tl.where((rotary & 1) == 0, 0x80000000, 0), tl.uint32)
        rotated = tl.cast(partner_bits ^ sign_mask, tl.float32, bitcast=True)
        x_cos = value * cos_value
        rotated_sin = rotated * sin_value
        result = x_cos + rotated_sin
        destination = batch * CB + head * CH + position * CS + rotary * CW
        tl.store(CACHE_K + destination, tl.where(rotary < ROTARY, result, value), mask)
        v = tl.load(V + batch * VB + head * VH + rotary * VW, mask, 0.0)
        tl.store(CACHE_V + destination, v, mask)


def apply_rope_cache(query, key, value, sin, cos, position, cache_key, cache_value):
    output = torch.empty(query.shape, dtype=torch.float32, device=query.device)
    block = 256
    _rope_cache[(triton.cdiv(query.numel(), block), 2)](
        key, query, value, sin, cos, cache_key, cache_value, output, position,
        key.stride(0), key.stride(2), key.stride(3), *query.stride(),
        value.stride(0), value.stride(2), value.stride(3), *cache_key.stride(),
        *sin.stride(), *cos.stride(), query.shape[0], query.shape[2], query.shape[3],
        sin.shape[1], block, num_warps=4, num_stages=1, enable_fp_fusion=False,
        allow_flush_denorm=False, reorder_instr=0)
    return output
