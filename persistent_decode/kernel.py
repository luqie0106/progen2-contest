"""gfx936 local persistence: 80 workers, 168 independent output tiles."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, B, Q, Y, M: tl.constexpr, SX: tl.constexpr,
             WORKERS: tl.constexpr):
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    # A worker completes every K reduction itself. No split-K, queue or barrier.
    for tile in range(tl.program_id(0), 168, WORKERS):
        cols = tile * 64 + tl.arange(0, 64)
        acc = tl.zeros((16, 64), tl.float32)
        for k in range(24):
            ks = k * 64 + kk
            a = tl.load(X + rows[:, None] * SX + ks[None, :],
                        rows[:, None] < M, other=0)
            b = tl.load(W + cols[None, :] * 1536 + ks[:, None])
            acc = tl.dot(a, b, acc, input_precision='ieee')
        if tile < 72:
            tl.store(Q + rows[:, None] * 4608 + cols[None, :], acc,
                     rows[:, None] < M)
        else:
            bias = tl.load(B + cols - 4608)
            # Materialized FP32 accumulator, then FP32 bias; no low precision.
            value = acc + bias[None, :]
            tl.store(Y + rows[:, None] * 6144 + cols[None, :] - 4608,
                     value, rows[:, None] < M)


def project(x, weight, bias, *, persistent=True, workers=None):
    if (x.dtype != torch.float32 or weight.dtype != torch.float32
            or bias.dtype != torch.float32 or x.shape[1:] != (1, 1536)
            or x.shape[0] not in (1, 4, 8) or x.stride(-1) != 1
            or weight.shape != (10752, 1536) or not weight.is_contiguous()
            or bias.shape != (6144,) or not bias.is_contiguous()):
        raise ValueError('Expected current FP32 joined projection contract')
    m = x.shape[0]
    q = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
    y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
    if workers is None:
        workers = 80 if persistent else 168
    if workers not in (80, 84, 160, 168):
        raise ValueError('Unregistered worker count')
    compiled = _project[(workers,)](x, weight, bias, q, y, m, x.stride(0),
                                    workers, num_warps=4, num_stages=1,
                                    enable_fp_fusion=False)
    return (q, y), compiled
