"""One fixed FP32 GEMV: four output rows/CTA, full K, batch weight reuse."""
import torch
import triton
import triton.language as tl

COMPILED = {}


@triton.jit
def _joined_gemv(X, W, Y, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = tl.arange(0, BK)
    # Each W tile is loaded once, then reused for the statically unrolled batch.
    weight = tl.load(W + rows[:, None] * K + k[None, :],
                     (rows[:, None] < N) & (k[None, :] < K), 0.0)
    for batch in tl.static_range(M):
        x = tl.load(X + batch * K + k, k < K, 0.0)
        products = weight * x[None, :]
        total = tl.sum(products, axis=1)
        tl.store(Y + batch * N + rows, total, rows < N)


def joined_linear(x, weight):
    if (x.dtype != torch.float32 or weight.dtype != torch.float32
            or not x.is_cuda or x.device != weight.device
            or x.shape not in ((1, 1, 1536), (4, 1, 1536))
            or weight.shape != (10752, 1536)
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError('Require contiguous FP32 joined decode M1/M4 N10752 K1536')
    m = x.shape[0]
    output = torch.empty((m, 1, 10752), device=x.device, dtype=torch.float32)
    COMPILED[m] = _joined_gemv[(2688,)](
        x, weight, output, m, 10752, 1536, 2048,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
        allow_flush_denorm=False, reorder_instr=0)
    return output
