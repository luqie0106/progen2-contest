"""Enumerate FP32 native-Add propagation; no model installation or performance test."""
from collections import Counter
from itertools import product
import json

from residual_add_experiment.common import compare, sha, write


VALUES = [0x00000000, 0x80000000, 0x3f800000, 0xbf800000,
          0x00000001, 0x80000001, 0x7f800000, 0xff800000,
          0x7fc00001, 0xffc00001, 0x7fc00123, 0xffc00123,
          0x7f800001, 0xff800001, 0x7f800123, 0xff800123]


def cases():
    return list(product(VALUES, repeat=3))


def quiet_nan(bits):
    return bits | 0x00400000 if bits & 0x7f800000 == 0x7f800000 and bits & 0x007fffff else None


def propagation(left, right, output):
    matches = [name for name, bits in [('left', left), ('right', right)]
               if quiet_nan(bits) is not None and quiet_nan(bits) == output]
    return '+'.join(matches) if matches else 'neither'


def tensor_bits(tensor):
    import torch
    return [int(v) & 0xffffffff for v in tensor.detach().cpu().contiguous().view(-1).view(torch.int32).tolist()]


def make_inputs(torch, rows, device):
    """Construct by integer bits: do not quiet signaling NaNs during Python conversion."""
    padded = rows + [(0, 0, 0)] * (1536 - len(rows))
    return tuple(torch.tensor([r[column] if r[column] < 0x80000000 else r[column] - 0x100000000
                               for r in padded], dtype=torch.int32, device=device)
                 .view(torch.float32).reshape(1, 1, 1536) for column in range(3))


def observe(torch, operands, launch):
    a, m, x = operands
    t = a + m
    y = t + x
    swapped_t = m + a
    swapped_first_y = swapped_t + x
    swapped_final_y = x + t
    candidate, compiled = launch(a, m, x)
    return {'native_t': t, 'native_y': y, 'swapped_t': swapped_t,
            'swapped_first_y': swapped_first_y, 'swapped_final_y': swapped_final_y,
            'candidate_y': candidate}, compiled


def probe(args, torch, result, save_artifacts):
    from residual_add_experiment.kernel import launch as base_launch
    from functools import partial
    launch = partial(base_launch, variant=args.variant)
    result['variant'] = args.variant
    all_cases = cases()
    rows = []
    result['chunks'] = []
    result['case_count'] = len(all_cases)
    result['values_hex'] = [f'{v:08x}' for v in VALUES]
    result['scope'] = 'Synthetic native propagation only; completed is not numerical acceptance; no timing'
    with torch.inference_mode():
        for begin in range(0, len(all_cases), 1536):
            batch = all_cases[begin:begin + 1536]
            inputs = make_inputs(torch, batch, args.device)
            before = [tensor_bits(t) for t in inputs]
            observed, compiled = observe(torch, inputs, launch)
            baseline = {k: tensor_bits(v) for k, v in observed.items()}
            repeat_checks = []
            for _ in range(args.repeats - 1):
                repeated, _ = observe(torch, inputs, launch)
                repeat_checks.append({k: compare(v[:, :, :len(batch)], observed[k][:, :, :len(batch)])
                                      for k, v in repeated.items()})
            if any(tensor_bits(t) != bits for t, bits in zip(inputs, before)):
                raise RuntimeError('Probe input bits changed')
            chunk = {'begin': begin, 'valid_cases': len(batch), 'repeat_checks': repeat_checks,
                     'candidate_vs_native': compare(observed['candidate_y'][:, :, :len(batch)],
                                                    observed['native_y'][:, :, :len(batch)])}
            result['chunks'].append(chunk)
            for i, (a, m, x) in enumerate(batch):
                row = {'case_index': begin + i, 'a': f'{a:08x}', 'm': f'{m:08x}', 'x': f'{x:08x}'}
                row.update({key: f'{value[i]:08x}' for key, value in baseline.items()})
                row['first_add_nan_source'] = propagation(a, m, baseline['native_t'][i])
                row['final_add_nan_source'] = propagation(baseline['native_t'][i], x, baseline['native_y'][i])
                row['candidate_equal'] = baseline['candidate_y'][i] == baseline['native_y'][i]
                rows.append(row)
            # Save partial rows as well, so an interruption does not discard earlier batches.
            write(args.out / 'matrix.json', rows)
            if any(not metric['bitwise_equal'] for repeat in repeat_checks for metric in repeat.values()):
                raise RuntimeError('Native/candidate repeatability gate failed')
        from residual_add_experiment.run import edge_inputs
        result['edge_checks'] = {}
        for i, operands in enumerate(edge_inputs(torch, args.device)):
            y, _ = launch(*operands)
            result['edge_checks'][f'edge_{i}'] = compare(y, (operands[0] + operands[1]) + operands[2])
        result['artifact_gate'] = save_artifacts(compiled, args.out)
        # Diagnostic identity trace, outside the matrix observations. No performance inference.
        inputs = make_inputs(torch, all_cases[:1536], args.device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function('probe_native_first_add'):
                t = inputs[0] + inputs[1]
            with torch.profiler.record_function('probe_native_final_add'):
                y = t + inputs[2]
            with torch.profiler.record_function('probe_candidate_double_add'):
                candidate, _ = launch(*inputs)
            torch.cuda.synchronize(args.device)
        path = args.out / 'identity.trace.json'
        prof.export_chrome_trace(str(path))
        trace = json.loads(path.read_text())
        result['identity_trace'] = {'sha256': sha(path), 'kernel_names': [e['name'] for e in trace['traceEvents']
                                                                       if e.get('cat') == 'kernel']}
    result['matrix_sha256'] = sha(args.out / 'matrix.json')
    result['candidate_mismatches'] = sum(not row['candidate_equal'] for row in rows)
    result['first_add_nan_source_counts'] = dict(Counter(row['first_add_nan_source'] for row in rows))
    result['final_add_nan_source_counts'] = dict(Counter(row['final_add_nan_source'] for row in rows))
    all_passed = (result['candidate_mismatches'] == 0 and result['artifact_gate']['passed'] and
                  all(m['bitwise_equal'] for m in result['edge_checks'].values()))
    result['decision'] = ('NEED MORE EVIDENCE: diagnostic gates passed; no timing or integration' if all_passed else
                          'NO-GO for timing: strict matrix/edge/artifact gate failed')
