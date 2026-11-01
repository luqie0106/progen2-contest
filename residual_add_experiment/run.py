"""Explicit HIP-only capture/replay. Does not install candidate in the model."""
import argparse
import dataclasses
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_add_experiment.common import Capture, compare, provenance, sha, tensor_info, write


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return n


def environment(torch, device):
    import triton
    return {'torch': torch.__version__, 'hip': torch.version.hip, 'triton': triton.__version__,
            'pid': os.getpid(), 'env': {k: v for k, v in os.environ.items() if k.startswith(
                ('PROGEN_', 'HIP_', 'HSA_', 'ROCR_', 'CUDA_', 'PYTORCH_'))},
            'device': torch.cuda.get_device_name(device), 'properties': str(torch.cuda.get_device_properties(device)),
            'torch_config': torch.__config__.show()}


def capture(args, torch, result):
    import inspect
    import public_test as contest
    sys.path.insert(0, str(ROOT / 'tools'))
    from qkv_combination_worker import identity
    solution = contest.load_solution(ROOT / 'qkv_fp32_optimized', args.assets / 'checkpoints/progen2-medium',
                                     args.assets / 'tokenizer.json', args.device)
    result['identity'] = identity(solution, 'qkv_fp32_optimized')
    result['assets_sha256'] = {str(p): sha(p) for p in [args.assets / 'tokenizer.json',
                              args.assets / 'checkpoints/progen2-medium/config.json',
                              args.assets / 'checkpoints/progen2-medium/pytorch_model.bin']}
    block = solution.model.transformer.h[0]
    source = Path(inspect.getsourcefile(type(block)))
    result['loaded_block_source'] = {'path': str(source), 'sha256': sha(source)}
    if sha(source) != sha(ROOT / 'progen2/models/progen/modeling_progen.py'):
        raise RuntimeError('Loaded model source differs from audited source')
    case = next(c for c in json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
                if c['id'] == 'load1_b1_l32_g256')
    hook = Capture(block)
    try:
        outputs = solution.generate(case['prefixes'], 2)
    finally:
        hook.close()
    torch.cuda.synchronize(args.device)
    result['outputs'] = outputs
    result['token_equal'] = outputs == [s[:2] for s in case['reference_outputs']]
    if not result['token_equal'] or hook.calls != 2 or set(hook.tensors) != {'a', 'm', 'x', 'y'}:
        raise RuntimeError('Capture output or invocation identity failed')
    tensors = hook.tensors
    if any(tuple(t.shape) != (1, 1, 1536) or t.dtype != torch.float32 for t in tensors.values()):
        raise RuntimeError('Unexpected capture shape/dtype')
    result['tensors'] = {k: tensor_info(t) for k, t in tensors.items()}
    with torch.inference_mode():
        result['live_reconstruction'] = compare((tensors['a'] + tensors['m']) + tensors['x'], tensors['y'])
    if not result['live_reconstruction']['bitwise_equal']:
        raise RuntimeError('Saved operands do not reconstruct live Block output')
    # torch.save retains original storage, offsets, strides and shared-storage relationships.
    torch.save(tensors, args.out / 'capture.pt')
    result['capture_sha256'] = sha(args.out / 'capture.pt')
    result['scope'] = 'Block0 first decode, two normal greedy steps; not full-generation acceptance'


def metadata_dict(metadata):
    """Convert metadata recursively, including a nested Triton GPUTarget."""
    if metadata is None or isinstance(metadata, (str, bool, int, float)):
        return metadata
    if dataclasses.is_dataclass(metadata):
        return metadata_dict(dataclasses.asdict(metadata))
    if callable(getattr(metadata, '_asdict', None)):
        return metadata_dict(dict(metadata._asdict()))
    if isinstance(metadata, Mapping):
        if not all(isinstance(key, str) for key in metadata):
            raise TypeError('Compiled metadata mapping requires string keys')
        return {key: metadata_dict(value) for key, value in metadata.items()}
    if isinstance(metadata, (list, tuple)):
        return [metadata_dict(value) for value in metadata]
    if hasattr(metadata, '__dict__'):
        return metadata_dict(dict(vars(metadata)))
    raise TypeError(f'Unsupported compiled metadata type: {type(metadata).__module__}.{type(metadata).__qualname__}')


def selected_add_dependencies(llvm, adds):
    """Permit bitcast/select and exact single-float-vector lane 0 conversions."""
    definitions = dict(re.findall(r'(?m)^\s*(%[\w.]+)\s*=\s*([^\n]+)', llvm))
    def depends(value, target, seen=None):
        if value == target:
            return True
        seen = set() if seen is None else seen
        if value in seen:
            return False
        seen = seen | {value}
        expression = definitions.get(value, '')
        extracted = re.match(r'extractelement\s+<1\s+x\s+float>\s+(%[\w.]+),\s+i(?:32|64)\s+0(?:,|\s|$)', expression)
        inserted = re.match(r'insertelement\s+<1\s+x\s+float>\s+poison,\s+float\s+(%[\w.]+),\s+i(?:32|64)\s+0(?:,|\s|$)', expression)
        if extracted or inserted:
            return depends((extracted or inserted).group(1), target, seen)
        if not re.match(r'(?:bitcast|select)\b', expression):
            return False
        return any(depends(v, target, seen) for v in re.findall(r'%[\w.]+', expression))
    if len(adds) != 2:
        return False
    intermediate = any(depends(v, adds[0][0]) for v in re.findall(r'%[\w.]+', adds[1][1]))
    stores = [line for line in llvm.splitlines() if re.search(r'\bstore\b|@llvm\.masked\.store', line)]
    output = any(depends(v, adds[1][0]) for line in stores for v in re.findall(r'%[\w.]+', line))
    return intermediate and output


def artifacts(compiled, out, variant='original'):
    folder = out / 'compiled'
    folder.mkdir()
    assembly = {}
    for key, value in compiled.asm.items():
        if isinstance(value, (bytes, str)):
            raw = value.encode() if isinstance(value, str) else value
            (folder / ('kernel.' + key)).write_bytes(raw)
            assembly[key] = raw.decode(errors='replace')
    metadata = compiled.metadata
    md = metadata_dict(metadata)
    if not isinstance(md, dict):
        raise TypeError('Top-level compiled metadata must describe named fields')
    write(folder / 'metadata.json', md)
    llvm, machine = assembly.get('llir', ''), assembly.get('amdgcn', '')
    # Conservative gate only: exact dependence and denorm mode still need human ISA review.
    relaxed = re.findall(r'\bfadd\s+(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b[^\n]*', llvm)
    fp32_type = r'(?:float|<1\s+x\s+float>)'
    adds = re.findall(r'(%[\w.]+)\s*=\s*fadd\s+' + fp32_type + r'\s+([^\n]+)', llvm)
    dependent = len(adds) == 2 and bool(re.search(re.escape(adds[0][0]) + r'(?=[,\s]|$)', adds[1][1]))
    checks = {'llvm_present': bool(llvm), 'machine_present': bool(machine),
              'at_least_two_fp32_fadds': len(adds) >= 2,
              'exact_two_dependent_scalar_or_v1_fadds': dependent,
              'relaxed_add_absent': not relaxed,
              'at_least_two_machine_adds': len(re.findall(r'\bv_add_f32(?:_e(?:32|64))?\b', machine)) >= 2,
              'no_fp64_add': not re.search(r'\bfadd\s+double\b|\bv_add_f64\b', llvm + machine),
              'fusion_disabled': md.get('enable_fp_fusion') is False,
              'flush_denorm_disabled': md.get('allow_flush_denorm') is False,
              'reorder_disabled': md.get('reorder_instr') == 0}
    if variant == 'nan-right':
        del checks['exact_two_dependent_scalar_or_v1_fadds']
        checks.update({
            'two_fadds_connected_via_select_bitcast_v1_lane0_and_stored': selected_add_dependencies(llvm, adds),
            'two_selects_present': len(re.findall(r'\bselect\b', llvm)) >= 2,
            'two_nan_unsigned_checks': len(re.findall(r'\bicmp\s+ugt[^\n]*\b2139095040\b', llvm)) >= 2,
            'two_quiet_bit_ors': len(re.findall(r'\bor\b[^\n]*\b4194304\b', llvm)) >= 2})
    elif variant != 'original':
        raise ValueError('Unknown artifact variant')
    result = {'checks': checks, 'passed': all(checks.values()),
              'variant': variant,
              'note': 'Not formal equivalence; inspect dependent adds and denorm mode in target ISA.',
              'files_sha256': {p.name: sha(p) for p in folder.iterdir()}}
    write(folder / 'gate.json', result)
    return result


def edge_inputs(torch, device):
    bits = [0, -2147483648, 1, -2147483647, 8388607, 8388608, 1065353216,
            -1082130432, 2139095039, -8388609, 2139095040, -8388608, 2143289345]
    z = torch.tensor(bits, dtype=torch.int32, device=device).view(torch.float32)
    z = z.repeat((1536 + len(bits) - 1) // len(bits))[:1536].reshape(1, 1, 1536)
    return [(z, -z, torch.ones_like(z)), (z, z.roll(1, -1), z.roll(2, -1)),
            (torch.full_like(z, 2**24), torch.ones_like(z), torch.full_like(z, -(2**24)))]


def diagnose(args, torch, result):
    """No model, capture, timing or changed acceptance; expose edge mismatch bits."""
    from residual_add_experiment.kernel import launch as base_launch
    from functools import partial
    launch = partial(base_launch, variant=args.variant)
    result['variant'] = args.variant
    result['numeric'] = {}
    with torch.inference_mode():
        for i, operands in enumerate(edge_inputs(torch, args.device)):
            reference = (operands[0] + operands[1]) + operands[2]
            y, compiled = launch(*operands)
            metrics = compare(y, reference)
            for sample in metrics['mismatch_examples']:
                index = sample['flat_index']
                sample['input_bits_a_m_x'] = [f'{int(t.cpu().contiguous().view(torch.int32).flatten()[index]) & 0xffffffff:08x}'
                                              for t in operands]
            result['numeric'][f'edge_{i}'] = metrics
        result['artifact_gate'] = artifacts(compiled, args.out, args.variant)
    result['decision'] = ('NO-GO for timing: strict edge/artifact gate failed' if
                          not result['artifact_gate']['passed'] or
                          not all(m['bitwise_equal'] for m in result['numeric'].values()) else
                          'NEED MORE EVIDENCE: diagnostic only')
    result['scope'] = 'Synthetic bit diagnostics only; completed does not mean numerical acceptance'


def nan_propagation(args, torch, result):
    from residual_add_experiment.nan_probe import probe
    return probe(args, torch, result, lambda c, out: artifacts(c, out, args.variant))


def extended(args, torch, result):
    from residual_add_experiment.extended_check import run
    return run(args, torch, result, lambda c, out: artifacts(c, out, 'nan-right'))


def replay(args, torch, result):
    from residual_add_experiment.kernel import launch as base_launch
    from functools import partial
    launch = partial(base_launch, variant=args.variant)
    result['variant'] = args.variant
    if args.variant == 'nan-right':
        if args.extended_evidence is None:
            raise ValueError('--extended-evidence is required before nan-right real-input replay/timing')
        from residual_add_experiment.replay_evidence import verify
        result['extended_evidence'] = verify(args.extended_evidence, result['provenance']['source_sha256'], result['environment'])
    manifest = json.loads((args.capture / 'result.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed' or manifest['mode'] != 'capture':
        raise RuntimeError('Capture was not completed')
    if sha(args.capture / 'capture.pt') != manifest['capture_sha256']:
        raise RuntimeError('Capture hash mismatch')
    if manifest['provenance']['source_sha256'] != result['provenance']['source_sha256']:
        raise RuntimeError('Source identity changed since capture; create a new capture')
    if any(manifest['environment'][k] != result['environment'][k] for k in ('torch', 'hip', 'device', 'torch_config', 'triton', 'env')):
        raise RuntimeError('Runtime identity changed since capture')
    # Only load the trusted capture generated by this tool (pickle format).
    data = torch.load(args.capture / 'capture.pt', map_location=args.device, weights_only=True)
    result['capture_sha256'] = manifest['capture_sha256']
    result['replay_tensors'] = {k: tensor_info(v) for k, v in data.items()}
    for name, t in data.items():
        old = manifest['tensors'][name]
        if any(tensor_info(t)[k] != old[k] for k in ('shape', 'stride', 'storage_offset', 'dtype', 'storage_bytes')):
            raise RuntimeError('Replay layout mismatch')
    a, m, x = (data[k] for k in ('a', 'm', 'x'))
    original_inputs = {k: data[k].cpu().clone() for k in ('a', 'm', 'x')}
    def reference():
        return (a + m) + x
    def candidate():
        return launch(a, m, x)[0]
    with torch.inference_mode():
        expected = reference()
        y, compiled = launch(a, m, x)
        result['numeric'] = {'live_anchor': compare(expected, data['y']), 'candidate': compare(y, expected),
                             'reference_repeat': compare(reference(), expected)}
        # Cancellation, denormals, signed zeros, overflow, infinities and NaN payloads.
        fixtures = edge_inputs(torch, args.device)
        for i, operands in enumerate(fixtures):
            r = (operands[0] + operands[1]) + operands[2]
            result['numeric'][f'edge_{i}'] = compare(launch(*operands)[0], r)
        result['artifact_gate'] = artifacts(compiled, args.out, args.variant)
        if not result['artifact_gate']['passed'] or not all(v['bitwise_equal'] for v in result['numeric'].values()):
            raise RuntimeError('Numeric/artifact gate failed; stop before timing')
        torch.save({'native_y_bits': expected.cpu().contiguous().view(torch.int32),
                    'candidate_y_bits': y.cpu().contiguous().view(torch.int32)}, args.out / 'output_bits.pt')
        result['output_bits_sha256'] = sha(args.out / 'output_bits.pt')
        for fn in (reference, candidate):
            for _ in range(args.warmup):
                fn()
        torch.cuda.synchronize(args.device)
        samples = []
        result['samples'] = samples
        result['timing_config'] = {'warmup': args.warmup, 'blocks': args.blocks, 'iterations': args.iterations,
                                   'event_metric': 'queued stream-event span, including host feeding bubbles',
                                   'host_metric': 'per-call synchronized wall time, including allocation and wrapper cost'}
        for block in range(args.blocks):
            for stage, fn in [('A1', reference), ('B1', candidate), ('B2', candidate), ('A2', reference)]:
                stage_started_utc = datetime.now(timezone.utc).isoformat()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    fn()
                end.record()
                end.synchronize()
                # Event span can include host feeding bubbles; not pure summed Kernel duration.
                event_us = start.elapsed_time(end) * 1000 / args.iterations
                host = []
                for _ in range(args.iterations):
                    torch.cuda.synchronize(args.device)
                    t0 = time.perf_counter_ns()
                    fn()
                    torch.cuda.synchronize(args.device)
                    host.append((time.perf_counter_ns() - t0) / 1000)
                samples.append({'block': block, 'stage': stage, 'stream_event_us_per_call': event_us,
                                'synchronized_host_us': host, 'started_utc': stage_started_utc,
                                'finished_utc': datetime.now(timezone.utc).isoformat()})
        result['samples'] = samples
        result['profiles'] = {}
        for name, fn, count in [('reference', reference, 2), ('candidate', candidate, 1)]:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA], profile_memory=True) as prof:
                fn()
                torch.cuda.synchronize(args.device)
            trace = args.out / (name + '.trace.json')
            prof.export_chrome_trace(str(trace))
            kernels = [e for e in json.loads(trace.read_text())['traceEvents'] if e.get('cat') == 'kernel']
            result['profiles'][name] = {'kernel_count': len(kernels), 'expected_kernel_count': count,
                                         'names': [e['name'] for e in kernels], 'trace_sha256': sha(trace),
                                         'profiled_kernel_duration_us': sum(e['dur'] for e in kernels),
                                         'scope': 'One diagnostic invocation after timing; not steady-state latency'}
            if len(kernels) != count:
                raise RuntimeError('Launch-count gate failed; inspect raw trace')
        result['post_timing_candidate'] = compare(candidate(), expected)
        result['post_timing_reference'] = compare(reference(), expected)
        if not result['post_timing_candidate']['bitwise_equal'] or not result['post_timing_reference']['bitwise_equal']:
            raise RuntimeError('Post-timing mismatch')
        result['inputs_unchanged'] = {k: compare(data[k], v) for k, v in original_inputs.items()}
        if not all(v['bitwise_equal'] for v in result['inputs_unchanged'].values()):
            raise RuntimeError('Input mutation detected')
    result['decision'] = 'NEED MORE EVIDENCE: inspect ISA and timing; no automatic integration/full-token acceptance'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('capture', 'replay', 'diagnose', 'nan-propagation', 'extended'):
        c = sub.add_parser(mode)
        c.add_argument('--out', type=Path, required=True)
        c.add_argument('--device', default='cuda:0')
        if mode == 'capture':
            c.add_argument('--assets', type=Path, default=ROOT / 'progen2')
        elif mode == 'replay':
            c.add_argument('--capture', type=Path, required=True)
            c.add_argument('--warmup', type=positive, default=20)
            c.add_argument('--blocks', type=positive, default=5)
            c.add_argument('--iterations', type=positive, default=100)
            c.add_argument('--extended-evidence', type=Path)
        elif mode == 'nan-propagation':
            c.add_argument('--repeats', type=positive, default=3)
        elif mode == 'extended':
            c.add_argument('--repeats', type=positive, default=3)
            c.add_argument('--seed', type=int, default=20261101)
        if mode in ('nan-propagation', 'diagnose', 'replay'):
            c.add_argument('--variant', choices=('original', 'nan-right'), default='original')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'running', 'mode': args.mode, 'argv': sys.argv, 'provenance': provenance(),
              'started_utc': datetime.now(timezone.utc).isoformat()}
    write(args.out / 'result.json', result)
    try:
        import torch
        import public_test as contest
        contest.configure_runtime()
        if torch.version.hip is None or not torch.cuda.is_available():
            raise RuntimeError('Real HIP/DCU required; CPU simulation is not hardware validation')
        torch.cuda.set_device(args.device)
        result['environment'] = environment(torch, args.device)
        {'capture': capture, 'replay': replay, 'diagnose': diagnose,
         'nan-propagation': nan_propagation, 'extended': extended}[args.mode](args, torch, result)
        result['status'] = 'completed'
    except Exception:
        result['status'] = 'failed'
        result['error'] = traceback.format_exc()
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(args.out / 'result.json', result)


if __name__ == '__main__':
    main()
