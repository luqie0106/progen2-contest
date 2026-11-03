"""Observe exact call-site roles in one auxiliary eager step, outside all timers."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import json

from module_report import cpu_link_index, device_kind


@contextmanager
def tagged_attribute(owner, name, role, layer, torch, labels):
    original = getattr(owner, name)
    own_attribute = name in owner.__dict__
    calls = 0

    def observed(*args, **kwargs):
        nonlocal calls
        index = layer(args) if callable(layer) else layer
        if index is None:
            index = calls
        calls += 1
        label = f'diagnostic-role|{role}|{index}'
        labels.add(label)
        with torch.profiler.record_function(label):
            return original(*args, **kwargs)

    setattr(owner, name, observed)
    try:
        yield
    finally:
        if own_attribute:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


@contextmanager
def tagged_part(parts, name, role, layer, torch, labels):
    original = parts[name]
    label = f'diagnostic-role|{role}|{layer}'
    labels.add(label)

    def observed(*args, **kwargs):
        with torch.profiler.record_function(label):
            return original(*args, **kwargs)

    parts[name] = observed
    try:
        yield
    finally:
        parts[name] = original


def launch_key(event):
    """Missing launch configuration cannot establish an exact symbol match."""
    args = event.get('args', {})
    if 'grid' not in args or 'block' not in args:
        return None
    return json.dumps([event['name'], args['grid'], args['block']], sort_keys=True)


def collect(solution, out):
    import torch
    out.mkdir(parents=True, exist_ok=False)
    labels = set()
    try:
        with ExitStack() as stack:
            for name, role, layer in (
                ('_joined_projection', 'joined_slice_bias', lambda args: args[0]),
                ('_compiled_linear', 'joined_gemm', None),
                ('_attention_fn', 'attention', None),
                ('_rope_cache', 'rope_kv_store', None),
                ('_compiled_tail', 'residual_layernorm', None),
            ):
                stack.enter_context(tagged_attribute(solution, name, role, layer, torch, labels))
            for i, block in enumerate(solution.blocks):
                stack.enter_context(tagged_attribute(block.attn.out_proj, 'forward', 'out_projection', i, torch, labels))
                stack.enter_context(tagged_attribute(block.ln_1, 'forward', 'residual_layernorm', i, torch, labels))
                for name, role in (('fc_out', 'fc_out'), ('act', 'gelu')):
                    stack.enter_context(tagged_part(solution._joined_parts[i], name, role, i, torch, labels))
            stack.enter_context(tagged_attribute(solution.model.transformer.ln_f, 'forward',
                                                 'residual_layernorm', 27, torch, labels))
            stack.enter_context(tagged_attribute(solution.model.lm_head, 'forward', 'lm_head', 27, torch, labels))
            # The completed request leaves exactly one unused cache position.
            # This extra step is semantic observation only, followed by reset.
            with torch.inference_mode(), solution._math(), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                solution._step()
                torch.cuda.synchronize()
        prof.export_chrome_trace(str(out / 'eager.trace.json'))
        events = prof.events()
        raw = list(prof.profiler.kineto_results.events())
        cpu = [event for event in events if device_kind(event) == 'CPU' and not event.is_async]
        index, _, policy = cpu_link_index(cpu, raw)
        roles = defaultdict(set)
        per_layer = defaultdict(float)
        counts = Counter()
        seen = set()
        for event in raw:
            if str(event.device_type()).split('.')[-1].upper() not in {'CUDA', 'HIP'}:
                continue
            if event.name() in labels:
                continue
            key = (event.name(), event.correlation_id(), event.linked_correlation_id(),
                   event.start_ns(), event.duration_ns(), event.device_index(), event.device_resource_id())
            if key in seen:
                continue
            seen.add(key)
            matches = index.get(event.linked_correlation_id(), [])
            if len(matches) != 1:
                counts['ambiguous' if matches else 'missing'] += 1
                # An unresolved occurrence invalidates symbol-only role inference.
                roles[event.name()].add('unresolved')
                continue
            parent = matches[0]
            while parent is not None and parent.name not in labels:
                parent = parent.cpu_parent
            role, layer = ('other_gpu', '-1') if parent is None else parent.name.split('|')[1:]
            roles[event.name()].add(role)
            per_layer[(role, int(layer))] += event.duration_ns() / 1000
            counts['correlated'] += 1
        trace = json.loads((out / 'eager.trace.json').read_text())['traceEvents']
        mapping = {}
        for event in trace:
            if event.get('cat') != 'kernel' or event.get('ph') != 'X':
                continue
            key = launch_key(event)
            candidates = roles.get(event['name'], set())
            if key is not None and len(candidates) == 1 and 'unresolved' not in candidates:
                mapping[key] = next(iter(candidates))
        result = {
            'mapping': mapping, 'cpu_link_policy': policy, 'counts': dict(counts),
            'unique_symbol_roles': {name: next(iter(values)) for name, values in roles.items()
                                    if len(values) == 1 and 'unresolved' not in values},
            'eager_per_layer_device_us': [dict(role=role, layer=layer, device_us=duration)
                                          for (role, layer), duration in sorted(per_layer.items())],
            'ambiguous_symbols': {name: sorted(values) for name, values in roles.items() if len(values) > 1},
            'scope': 'Auxiliary eager step. Per-layer durations are diagnostic, never Graph replay timings. '
                     'Graph role correspondence requires exact full symbol/grid/block and a unique observed role. '
                     'This correspondence does not recover Graph CPU/module attribution or prove capture completeness.',
        }
        (out / 'roles.json').write_text(json.dumps(result, indent=2) + '\n')
    finally:
        solution.reset()
