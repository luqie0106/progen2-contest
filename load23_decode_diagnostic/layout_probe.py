"""Matched 27-layer projection sweeps on public activations."""
import math
from pathlib import Path
from statistics import median

from linear_budget.policy import POSITIONS
from linear_budget.run import read
from mlp_native_common import sha, write

ROOT = Path(__file__).resolve().parents[1]
ORDER = ('A1', 'B1', 'B2', 'A2')
LAYERS = 27
POLICY = dict(positions=POSITIONS, layers=LAYERS, order=list(ORDER),
              samples_per_stage=20, warm_replays_per_stage=3, minimum_reduction_pct=2,
              control='current F168', candidate='F168 with contiguous K64 weight blocks',
              input_source='complete public request with current integration in eager decode',
              numeric='finite FP32, bitwise exact QKV and fc_in before and after Graph timing')
FCOUT_POLICY = dict(POLICY, control='accepted split-K4 N64', candidate='split-K4 N32 partial',
                    numeric='finite FP32, bitwise exact fc_out before and after Graph timing')


def configuration(mode):
    if mode == 'fcout-n32':
        return FCOUT_POLICY, mode, 6144, (1536,)
    return POLICY, 'layout', 1536, (4608, 6144)


def collect(model, case, positions):
    from load23_joined.solution import Solution as Joined

    saved = {}
    allocate = model._allocate
    selected = model._joined_projection
    position = None

    def observed_allocate(batch, capacity):
        nonlocal selected
        allocate(batch, capacity)
        selected = model._joined_projection
        if selected.__func__ is not Joined._joined_projection:
            raise ValueError('Public request did not select F168')

        def observed_projection(layer, x):
            nonlocal position
            if layer == 0:
                position = int(model._position.item())
            if position in positions:
                copied = x.clone()
                if copied.stride() != x.stride():
                    raise ValueError('Sampling changed activation stride')
                saved[position, layer] = copied
            return selected(layer, x)

        model._joined_projection = observed_projection

    mode = model.decode_mode
    model._allocate = observed_allocate
    try:
        model.reset()
        model.decode_mode = 'eager'
        tokens = model.generate(case['prefixes'], case['new_tokens'])
    finally:
        model.decode_mode = mode
        model._allocate = allocate
        model._joined_projection = selected
    return saved, tokens


def bitwise(torch, left, right, batch, widths=(4608, 6144)):
    return len(left) == len(right) == LAYERS and all(
        len(a) == len(b) == len(widths) and all(
            x.shape == y.shape == (batch, 1, width)
            and x.dtype == y.dtype == torch.float32 and bool(torch.isfinite(x).all())
            and torch.equal(x.view(torch.int32), y.view(torch.int32))
            for x, y, width in zip(a, b, widths))
        for a, b in zip(left, right))


def summarize(sweeps, positions, mode='joined-layout'):
    policy, _, _, _ = configuration(mode)
    if [row['position'] for row in sweeps] != positions:
        raise ValueError('Missing or reordered position sweeps')
    results = []
    for row in sweeps:
        stages = row['stages']
        if [stage['id'] for stage in stages] != list(ORDER):
            raise ValueError('Missing or reordered ABBA stages')
        samples = {stage['id']: stage['samples_ms'] for stage in stages}
        if any(len(xs) != policy['samples_per_stage'] or
               any(not math.isfinite(x) or x <= 0 for x in xs) for xs in samples.values()):
            raise ValueError('Invalid raw timing samples')
        a = median(samples['A1'] + samples['A2'])
        b = median(samples['B1'] + samples['B2'])
        reduction = 100 * (1 - b / a)
        mirrors = [100 * (1 - median(samples['B' + i]) / median(samples['A' + i])) for i in ('1', '2')]
        result = dict(position=row['position'], control_ms=a, reduction_pct=reduction,
                      mirrors_pct=mirrors, passed=reduction >= policy['minimum_reduction_pct']
                      and min(mirrors) > 0)
        result['n32_ms' if mode == 'fcout-n32' else 'packed_ms'] = b
        results.append(result)
    return results


def to_cpu(outputs):
    return [tuple(y.cpu() for y in pair) for pair in outputs]


def joined_functions(model):
    from layout_kernel import pack, project
    from persistent_decode.kernel import project as original

    weights, biases = model._joined_weights, model._joined_biases
    packed = [pack(weight) for weight in weights]

    def control(layer, x):
        pair, kernel = original(x, weights[layer], biases[layer], persistent=False, workers=168)
        return pair, (kernel,)

    def candidate(layer, x):
        pair, kernel = project(x, packed[layer], biases[layer])
        return pair, (kernel,)

    return {'A': control, 'B': candidate}, dict(packed_bytes=sum(w.numel() * w.element_size() for w in packed))


def fcout_functions(model):
    from fc_out_splitk4.kernel import project as original
    from fcout_n32 import project

    def invoke(fn, layer, x):
        fixed = model._fixed_fc_out[layer]
        y, kernels = fn(x, fixed.weight, fixed.bias)
        return (y,), kernels

    return {'A': lambda layer, x: invoke(original, layer, x),
            'B': lambda layer, x: invoke(project, layer, x)}, {}


def check_fcout_kernels(kernels, batch):
    accepted = read(ROOT / 'fc_out_full/prerequisite.json')['candidate_kernels'][str(batch)]
    expected = {(arm, role) for arm in ('A', 'B') for role in ('partial', 'finish')}
    if {(k['arm'], k['role']) for k in kernels} != expected:
        raise ValueError('Missing a partial or finish artifact')
    for kernel in kernels:
        role = kernel['role']
        digest = kernel['hsaco']['sha256']
        if kernel['arm'] == 'A' or role == 'finish':
            if digest != accepted[role]:
                raise ValueError('Control or shared finish binary differs from acceptance: ' + role)
        elif digest == accepted['partial']:
            raise ValueError('Candidate used the N64 partial')


def measure(model, case, torch, out, mode='joined-layout'):
    from fc_out_splitk4.probe import graph, metadata
    from linear_budget.probe import event_samples

    policy, stem, input_width, widths = configuration(mode)
    load, batch = case['id'], case['batch_size']
    positions = POSITIONS[load]
    write(out / f'{stem}-policy.json', policy)
    print('BEGIN sample public activations', load, flush=True)
    if mode == 'fcout-n32':
        from fcout_n32 import collect as collect_fcout
        saved, tokens = collect_fcout(model, case, positions)
        roles = ('partial', 'finish')
    else:
        saved, tokens = collect(model, case, positions)
        roles = ('joined',)
    write(out / f'{stem}-public-outputs.json', tokens)
    if (tokens != case['reference_outputs'] or not model._fc_out_enabled
            or set(saved) != {(pos, layer) for pos in positions for layer in range(LAYERS)}):
        raise ValueError('Incomplete exact public trajectory or sampled activations')

    functions, memory = fcout_functions(model) if mode == 'fcout-n32' else joined_functions(model)
    torch.cuda.synchronize()
    memory.update(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())
    write(out / f'{stem}-memory.json', memory)
    raw_path = out / f'{stem}-raw.json'
    raw = dict(load=load, numerical=[], sweeps=[], kernels=[])
    compiled = {(arm, role): [] for arm in functions for role in roles}
    with model._math():
        for pos in positions:
            inputs = [saved[pos, layer] for layer in range(LAYERS)]
            if any(x.shape != (batch, 1, input_width) or x.dtype != torch.float32 or
                   not bool(torch.isfinite(x).all()) for x in inputs):
                raise ValueError(f'Invalid real FP32 activations at position {pos}')
            values = {}
            for arm, fn in functions.items():
                outputs = []
                for layer, x in enumerate(inputs):
                    pair, kernels = fn(layer, x)
                    outputs.append(pair)
                    for role, kernel in zip(roles, kernels):
                        seen = compiled[arm, role]
                        if all(kernel is not previous for previous in seen):
                            seen.append(kernel)
                            raw['kernels'].append(dict(arm=arm, role=role, **metadata(
                                kernel, out, batch, f'{stem}-{arm}-{role}-{len(seen)}')))
                values[arm] = to_cpu(outputs)
            path = out / f'{stem}-values-{pos}.pt'
            torch.save(dict(inputs=[x.cpu() for x in inputs], **values), path)
            exact = bitwise(torch, values['A'], values['B'], batch, widths)
            raw['numerical'].append(dict(position=pos, file=path.name, sha256=sha(path),
                                         exact=exact, input_strides=[list(x.stride()) for x in inputs]))
            write(raw_path, raw)
            if not exact:
                raise ValueError(f'FP32 output mismatch at position {pos}')
        if any('hsaco' not in kernel for kernel in raw['kernels']):
            raise ValueError('Missing a compiled projection HSACO')
        if mode == 'fcout-n32':
            check_fcout_kernels(raw['kernels'], batch)

        for pos in positions:
            inputs = [saved[pos, layer] for layer in range(LAYERS)]
            expected = torch.load(out / f'{stem}-values-{pos}.pt', map_location='cpu', weights_only=True)
            captures = {}

            def graph_call(fn, arm, layer, x):
                outputs, kernels = fn(layer, x)
                if any(all(kernel is not previous for previous in compiled[arm, role])
                       for role, kernel in zip(roles, kernels)):
                    raise ValueError('Graph used an unrecorded projection kernel')
                return outputs

            for arm, fn in functions.items():
                callables = [lambda x, layer=layer, fn=fn, arm=arm: graph_call(fn, arm, layer, x)
                             for layer in range(LAYERS)]
                captures[arm] = graph(torch, callables, inputs)
            row = dict(position=pos, stages=[])
            raw['sweeps'].append(row)
            for stage in ORDER:
                arm = stage[0]
                replay, outputs = captures[arm]
                for _ in range(policy['warm_replays_per_stage']):
                    replay.replay()
                exact_before = bitwise(torch, to_cpu(outputs), expected[arm], batch, widths)
                record = dict(id=stage, exact_before=exact_before)
                row['stages'].append(record)
                write(raw_path, raw)
                if not exact_before:
                    raise ValueError(f'Graph output mismatch before {stage} at position {pos}')
                record['samples_ms'] = event_samples(torch, replay)
                write(raw_path, raw)
                record['exact_after'] = bitwise(torch, to_cpu(outputs), expected[arm], batch, widths)
                write(raw_path, raw)
                if not record['exact_after']:
                    raise ValueError(f'Graph output mismatch after {stage} at position {pos}')
            print('SWEEP_COMPLETE', load, pos, flush=True)
            del captures, replay, outputs


def review(folder, mode='joined-layout'):
    import torch
    from fc_out_integration.run import committed_hashes

    torch.set_num_threads(1)
    execution = read(folder / 'execution.json')
    if (execution['mode'] != mode
            or execution['sources'] != committed_hashes(execution['head'], execution['sources'])):
        raise ValueError('Execution sources differ from the recorded commit')

    policy, stem, input_width, widths = configuration(mode)
    accepted = read(ROOT / 'fc_out_full/prerequisite.json')
    cases = {c['id']: c for c in read(ROOT / 'public_test_data/public_cases.json')['loads']}
    rows = []
    for load, positions in POSITIONS.items():
        out = folder / load
        case = cases[load]
        batch = case['batch_size']
        if (read(out / f'{stem}-policy.json') != policy
                or read(out / f'{stem}-public-outputs.json') != case['reference_outputs']):
            raise ValueError('Probe policy or public outputs differ')
        identity = read(out / 'identity.json')
        if (identity['parameters_fp32'] is not True
                or any(identity[k] != v for k, v in accepted['runtime_identity'].items())):
            raise ValueError('Saved FP32 runtime identity differs')
        for role, digest in accepted['candidate_kernels'][str(batch)].items():
            if sha(out / f'b{batch}-{role}.hsaco') != digest:
                raise ValueError('Saved split-K4 artifact differs')
        raw = read(out / f'{stem}-raw.json')
        if raw['load'] != load or [n['position'] for n in raw['numerical']] != positions:
            raise ValueError('Missing real-input numerical evidence')
        for record in raw['numerical']:
            path = out / f"{stem}-values-{record['position']}.pt"
            if record['file'] != path.name or record['exact'] is not True or sha(path) != record['sha256']:
                raise ValueError('Invalid saved numeric artifact')
            values = torch.load(path, map_location='cpu', weights_only=True)
            if len(values['inputs']) != LAYERS or any(
                    x.shape != (batch, 1, input_width) or x.dtype != torch.float32
                    or not bool(torch.isfinite(x).all()) for x in values['inputs']):
                raise ValueError('Saved FP32 activations differ from the input contract')
            if not bitwise(torch, values['A'], values['B'], batch, widths):
                raise ValueError('Saved projection values differ')
        if {kernel['arm'] for kernel in raw['kernels']} != {'A', 'B'}:
            raise ValueError('Missing control or candidate binary')
        for kernel in raw['kernels']:
            item = kernel['hsaco']
            if Path(item['file']).name != item['file'] or sha(out / item['file']) != item['sha256']:
                raise ValueError('Saved projection binary differs')
        if mode == 'fcout-n32':
            check_fcout_kernels(raw['kernels'], batch)
        if any(stage['exact_before'] is not True or stage['exact_after'] is not True
               for row in raw['sweeps'] for stage in row['stages']):
            raise ValueError('Graph output validation failed')
        rows.append(dict(load=load, positions=summarize(raw['sweeps'], positions, mode),
                         memory=read(out / f'{stem}-memory.json')))
    passed = all(p['passed'] for row in rows for p in row['positions'])
    return dict(decision='LOCAL_OPERATOR_PASS' if passed else 'NO_GAIN', loads=rows)
