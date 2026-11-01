"""Experiment-only variants. Frozen native source and production installer unchanged."""
import functools
import inspect

from mlp_native_decode_only.core import PHASE, ROUTES, phase_from_past, route


def install(holder, native, mode):
    from mlp_native_decode_only.core import install as frozen_install
    if mode == 'C':
        return frozen_install(holder, native)
    if mode not in ('B', 'B_no_counts', 'C_no_counts', 'B_inline', 'C_inline', 'C_run'):
        raise ValueError(mode)
    # Construct once, outside timing, from the frozen implementation. This avoids
    # adding experiment-selection branches to forward and keeps single-factor diffs.
    source = inspect.getsource(frozen_install)
    if mode.startswith('B'):
        source = source.replace('return self.plan.forward(x) if use_native else self.original(x)',
                                'return self.original(x)')
    if mode.endswith('_no_counts'):
        source = source.replace("counts[(self.layer, self.role, phase, m, 'native' if use_native else 'aten')] += 1", 'pass')
    if mode.endswith('_inline'):
        # Preserve the redundant M calculation and every check, removing one frame only.
        body = inspect.getsource(route).splitlines()[1:]
        body = '\n'.join('            '+line[4:] for line in body)
        body = body.replace('weight', 'self.weight').replace('bias', 'self.bias')
        body = body.replace("return phase ==", "use_native = phase ==")
        source = source.replace('            use_native = route(x, self.weight, self.bias, phase)', body)
    if mode == 'C_run':
        source = source.replace('self.plan.forward(x)', 'self.plan.run(x, ROUTES[self.role][m])')
    namespace = dict(frozen_install.__globals__)
    native_experiment_source = getattr(native, '_routing_sources', None)
    if native_experiment_source is not None:
        native_experiment_source[mode] = source
    exec(compile(source, '<routing-experiment-'+mode+'>', 'exec'), namespace)
    return namespace['install'](holder, native)


def envelope(original, signature):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        token = PHASE.set(phase_from_past(bound.arguments.get('layer_past')))
        try:
            return original(*args, **kwargs)
        finally:
            PHASE.reset(token)
    return forward
