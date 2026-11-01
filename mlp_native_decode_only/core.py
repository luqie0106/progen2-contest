"""Frozen native routing; block layer_past supplies phase, never M alone."""
from collections import Counter
from contextvars import ContextVar
import functools
import inspect

ROUTES = {'fc_in': {1: 9751, 4: 9639, 8: 8957},
          'fc_out': {1: 10354, 4: 8891, 8: 9465}}
PHASE = ContextVar('mlp_native_decode_phase', default='unknown')


def phase_from_past(past):
    return 'decode' if past is not None and len(past) == 2 and past[0].shape[-2] > 0 else 'prefill'


def route(x, weight, bias, phase):
    m = x.numel() // x.shape[-1]
    supported = (x.is_cuda and x.dtype == weight.dtype and str(x.dtype) == 'torch.float32'
                 and x.device == weight.device and x.is_contiguous()
                 and weight.is_contiguous() and bias is not None and bias.is_contiguous()
                 and x.dim() == 3 and x.shape[1] == 1 and x.shape[-1] == weight.shape[1])
    return phase == 'decode' and m in (1, 4, 8) and supported


def install(model, native):
    import torch
    counts = Counter()
    class DecodeLinear(torch.nn.Module):
        def __init__(self, original, role, layer):
            super().__init__()
            self.original = original
            self.weight, self.bias = original.weight, original.bias
            self.role, self.layer = role, layer
            self.plan = native.LinearPlan(self.weight, self.bias, ROUTES[role])

        def forward(self, x):
            phase = PHASE.get(); m = x.numel() // x.shape[-1]
            use_native = route(x, self.weight, self.bias, phase)
            counts[(self.layer, self.role, phase, m, 'native' if use_native else 'aten')] += 1
            return self.plan.forward(x) if use_native else self.original(x)

    blocks = list(model.transformer.h)
    if len(blocks) != 27:
        raise ValueError('Expected 27 actual ProGen blocks')
    for layer, block in enumerate(blocks):
        original = block.forward
        signature = inspect.signature(original)
        def wrap(original, signature):
            @functools.wraps(original)
            def forward(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                token = PHASE.set(phase_from_past(bound.arguments.get('layer_past')))
                try:
                    return original(*args, **kwargs)
                finally:
                    PHASE.reset(token)
            return forward
        block.forward = wrap(original, signature)
        for role in ROUTES:
            setattr(block.mlp, role, DecodeLinear(getattr(block.mlp, role), role, layer).eval())
    return counts


def routing_rows(counts):
    return [dict(layer=k[0], role=k[1], phase=k[2], M=k[3], path=k[4], calls=v)
            for k, v in sorted(counts.items())]
