"""Runtime helpers extracted unchanged from the validated experimental modules."""
from torch.nn import functional as F


def tail(attention, mlp, residual, weight, bias, eps):
    h = (attention + mlp) + residual
    return h, F.layer_norm(h, (h.shape[-1],), weight, bias, eps)


def compile_options():
    import torch._inductor as ind
    import torch._inductor.config as cfg
    supported = cfg.get_config_copy()
    # Explicit options, no mode preset that can silently re-enable cudagraphs.
    options = dict(ind.list_mode_options()['max-autotune'])
    options.update({'max_autotune': True, 'triton.cudagraphs': False})
    if 'force_same_precision' in supported:
        options['force_same_precision'] = True
    if 'allow_tf32' in supported:
        options['allow_tf32'] = False
    return options, {k: v for k, v in supported.items()
                     if any(t in k for t in ('autotune', 'tf32', 'precision', 'cudagraph'))}
