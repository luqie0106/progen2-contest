"""Isolated N32 partial for the existing deterministic FP32 split-K4."""
import torch
import triton
import triton.language as tl

from fc_out_splitk4.kernel import _finish


@triton.jit
def _partial_n32(X, W, P, M: tl.constexpr):
    cols = tl.program_id(0) * 32 + tl.arange(0, 32)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 64)
    acc = tl.zeros((16, 32), tl.float32)
    for block in range(24):
        k = split * 1536 + block * 64 + kk
        x = tl.load(X + rows[:, None] * 6144 + k[None, :], rows[:, None] < M, other=0.)
        w = tl.load(W + cols[None, :] * 6144 + k[:, None])
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(P + (split * M + rows[:, None]) * 1536 + cols[None, :], acc, rows[:, None] < M)


def project(x, weight, bias):
    batch = x.shape[0]
    partial = torch.empty((4, batch, 1536), device=x.device, dtype=torch.float32)
    y = torch.empty((batch, 1, 1536), device=x.device, dtype=torch.float32)
    a = _partial_n32[(48, 4)](x, weight, partial, batch, num_warps=4, num_stages=1,
                              enable_fp_fusion=False)
    b = _finish[(triton.cdiv(batch * 1536, 256),)](partial, bias, y, batch, 256,
                                                  num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y, (a, b)


def collect(model, case, positions):
    """Observe post-GELU activations on the warmed integration's eager route."""
    saved = {}
    position = None
    mode = model.decode_mode
    original = tuple(part['fc_out'] for part in model._joined_parts)
    if any(fn is not fixed for fn, fixed in zip(original, model._fixed_fc_out)):
        raise ValueError('Expected the current split-K4 route before sampling')

    def observe(x, layer):
        nonlocal position
        if layer == 0:
            position = int(model._position.item())
        if position in positions:
            copied = x.clone()
            if copied.stride() != x.stride():
                raise ValueError('Sampling changed activation stride')
            saved[position, layer] = copied
        return original[layer](x)

    for layer, part in enumerate(model._joined_parts):
        part['fc_out'] = lambda x, layer=layer: observe(x, layer)
    try:
        model.reset()
        model.decode_mode = 'eager'
        tokens = model.generate(case['prefixes'], case['new_tokens'])
    finally:
        model.decode_mode = mode
        for part, fn in zip(model._joined_parts, original):
            part['fc_out'] = fn
    return saved, tokens
