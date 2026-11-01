"""Single pre-scale FP32/D96 candidate; original fp32_forward.py is preserved.

Online recurrence follows the installed flash_attn_triton.py:_attn_fwd_inner
(source SHA fe75f94c04769e588f4028e2039e2fb202a1fe218f672c7672c01ab32aa93374).
Addressing, masks, IEEE dot sites and single-query path are independently written.
No installed FlashAttention interface/autotuner/backward code is imported.
"""
import math
import struct
import torch
import triton
import triton.language as tl


@triton.jit
def _prefill(Q, K, V, O,
             qs0: tl.constexpr, qs1: tl.constexpr, qs2: tl.constexpr, qs3: tl.constexpr,
             ks0: tl.constexpr, ks1: tl.constexpr, ks2: tl.constexpr, ks3: tl.constexpr,
             vs0: tl.constexpr, vs1: tl.constexpr, vs2: tl.constexpr, vs3: tl.constexpr,
             H: tl.constexpr, L: tl.constexpr, A: tl.constexpr, CAUSAL: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, DP: tl.constexpr):
    block = tl.program_id(0)
    bh = tl.program_id(1)
    batch, head = bh // H, bh % H
    rows = block * BM + tl.arange(0, BM)
    dims = tl.arange(0, DP)
    columns = tl.arange(0, BN)
    q = tl.load(Q + batch * qs0 + head * qs1 + rows[:, None] * qs2 + dims[None, :] * qs3,
                (rows[:, None] < L) & (dims[None, :] < 96), 0.0)
    q = q.to(tl.float32) * tl.full((), A, tl.float32)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DP), tl.float32)
    end = L
    if CAUSAL:
        end = tl.minimum(L, (block + 1) * BM)
    for start in range(0, end, BN):
        keys = start + columns
        k = tl.load(K + batch * ks0 + head * ks1 + dims[:, None] * ks3 + keys[None, :] * ks2,
                    (dims[:, None] < 96) & (keys[None, :] < L), 0.0)
        k = k.to(tl.float32) * tl.full((), A, tl.float32)
        scores = tl.dot(q, k, input_precision='ieee', out_dtype=tl.float32)
        valid = (keys[None, :] < L) & (rows[:, None] < L)
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float('inf'))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        # Keep padded query rows from producing -inf - -inf NaNs.
        next_max = tl.where(rows < L, next_max, 0.0)
        probabilities = tl.exp(scores - next_max[:, None])
        alpha = tl.exp(maximum - next_max)
        v = tl.load(V + batch * vs0 + head * vs1 + keys[:, None] * vs2 + dims[None, :] * vs3,
                    (keys[:, None] < L) & (dims[None, :] < 96), 0.0)
        acc = acc * alpha[:, None]
        acc += tl.dot(probabilities, v, input_precision='ieee', out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probabilities, axis=1)
        maximum = next_max
    result = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(O + bh * L * 96 + rows[:, None] * 96 + dims[None, :], result,
             (rows[:, None] < L) & (dims[None, :] < 96))


@triton.jit
def _decode(Q, K, V, O,
            qs0: tl.constexpr, qs1: tl.constexpr, qs3: tl.constexpr,
            ks0: tl.constexpr, ks1: tl.constexpr, ks2: tl.constexpr, ks3: tl.constexpr,
            vs0: tl.constexpr, vs1: tl.constexpr, vs2: tl.constexpr, vs3: tl.constexpr,
            H: tl.constexpr, T: tl.constexpr, A: tl.constexpr,
            BN: tl.constexpr, DP: tl.constexpr):
    bh = tl.program_id(0)
    batch, head = bh // H, bh % H
    dims = tl.arange(0, DP)
    columns = tl.arange(0, BN)
    q = tl.load(Q + batch * qs0 + head * qs1 + dims * qs3, dims < 96, 0.0)
    q = q.to(tl.float32) * tl.full((), A, tl.float32)
    maximum = tl.full((), -float('inf'), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((DP,), tl.float32)
    # All cached KV are visible for the final-position single query. No square
    # causal mask or multi-query dot padding is used on this path.
    for start in range(0, T, BN):
        keys = start + columns
        k = tl.load(K + batch * ks0 + head * ks1 + keys[:, None] * ks2 + dims[None, :] * ks3,
                    (keys[:, None] < T) & (dims[None, :] < 96), 0.0)
        k = k.to(tl.float32) * tl.full((), A, tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(keys < T, scores, -float('inf'))
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        probabilities = tl.exp(scores - next_max)
        alpha = tl.exp(maximum - next_max)
        v = tl.load(V + batch * vs0 + head * vs1 + keys[:, None] * vs2 + dims[None, :] * vs3,
                    (keys[:, None] < T) & (dims[None, :] < 96), 0.0)
        acc = acc * alpha + tl.sum(probabilities[:, None] * v, axis=0)
        denominator = denominator * alpha + tl.sum(probabilities, axis=0)
        maximum = next_max
    tl.store(O + bh * 96 + dims, acc / denominator, dims < 96)


def forward(q, k, v, *, scale, causal, out=None):
    """Return dense [B,H,Q,96]; perform no input copies or dtype conversions."""
    if any(x.ndim != 4 or x.dtype != torch.float32 or x.device.type != 'cuda'
           or x.requires_grad for x in (q, k, v)):
        raise ValueError('Requires inference-only rank-4 FP32 CUDA/HIP tensors')
    b, h, length, d = q.shape
    if (b <= 0 or h != 16 or d != 96 or k.shape != v.shape
            or k.shape[:2] != (b, h) or k.shape[-1] != 96
            or k.device != q.device or v.device != q.device
            or not 0 < length <= k.shape[-2] <= 1024):
        raise ValueError('Unsupported shape/device')
    if any(s < 0 for x in (q, k, v) for s in x.stride()):
        raise ValueError('Negative strides are unsupported')
    if length != 1 and length != k.shape[-2]:
        raise ValueError('Cached multi-query chunks are not implemented')
    if length == 1 and causal:
        raise ValueError('Single-query decode requires verified all-KV-visible causal=False')
    if not isinstance(scale, float) or not (0 < scale < float('inf')):
        raise ValueError('Explicit finite positive Python float scale is required')
    if out is None:
        out = torch.empty((b, h, length, d), dtype=torch.float32, device=q.device)
    if (out.shape != q.shape or out.dtype != q.dtype or out.device != q.device
            or not out.is_contiguous() or out.requires_grad
            or any(out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in (q, k, v))):
        raise ValueError('Output must be a distinct dense FP32 buffer matching Q')
    a = struct.unpack("<f", struct.pack("<f", math.sqrt(scale)))[0]
    options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
                   allow_flush_denorm=False, reorder_instr=0)
    with torch.cuda.device(q.device):
        if length == 1:
            _decode[(b * h,)](q, k, v, out, q.stride(0), q.stride(1), q.stride(3),
                              *k.stride(), *v.stride(), h, k.shape[-2], a, 32, 128, **options)
        else:
            _prefill[(triton.cdiv(length, 16), b * h)](
                q, k, v, out, *q.stride(), *k.stride(), *v.stride(),
                h, length, a, bool(causal), 16, 32, 128, **options)
    return out
