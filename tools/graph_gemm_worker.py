#!/usr/bin/env python3
"""Bounded joined-GEMV screen or original four-load Benchmark on real gfx936."""
import argparse
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import compare, sha, write
from cross_module_gemm_worker import runtime, record_model
from full_step_graph_common import check_progress

BASE = '3321e466a48562fc950f95c0ad7b91ebb06f97cc'
NATIVE_SHA = 'a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10'


def identity():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Commit tracked changes before collecting hardware evidence')
    paths = git('ls-files', '*.py', '*.cpp').splitlines()
    prefixes = ('graph_gemm_b1_only/', 'graph_gemm_specialization/', 'cross_module_gemm/', 'full_step_graph/',
                'mlp_', 'qkv_', 'qk_', 'rope_', 'attention_', 'progen2/models/', 'baseline/')
    names = [p for p in paths if p.startswith(prefixes)]
    names += ['public_test.py', 'public_test_data/public_cases.json', 'tools/benchmark_inference.py', 'tools/compile_recording.py',
              'tools/graph_gemm_worker.py', 'tools/run_graph_gemm.py', 'tools/mlp_native_common.py',
              'tools/cross_module_gemm_worker.py', 'tools/mlp_native_environment.py']
    if (ROOT/'tools/graph_gemm_b1_common.py').exists():
        names += ['tools/graph_gemm_b1_common.py']
    return dict(commit=git('rev-parse', 'HEAD'), base=BASE,
                sources={p: sha(ROOT/p) for p in sorted(set(names))})


def pin_native(path, out):
    path = path.resolve()
    if sha(path) != NATIVE_SHA or path.stem != 'progen_mlp_native_d9b8d6505cff':
        raise ValueError('Require the accepted integration native binary; no rebuild')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from mlp_native import runtime as native_runtime
    native_runtime.load_native = lambda: native
    write(out/'extension-pin.json', dict(path=str(path), sha256=sha(native.__file__)))


def record_compiled(out):
    module = sys.modules.get('graph_gemm_specialization.kernel')
    for m, compiled in getattr(module, 'COMPILED', {}).items():
        artifacts = {}
        for kind, value in compiled.asm.items():
            if isinstance(value, (str, bytes)):
                path = out/('M'+str(m)+'.'+kind)
                path.write_bytes(value.encode() if isinstance(value, str) else value)
                artifacts[kind] = dict(path=path.name, sha256=sha(path))
        write(out/('M'+str(m)+'-compiled.json'), dict(metadata=str(compiled.metadata), artifacts=artifacts))


def kernel_screen(out, torch, contest):
    from cross_module_gemm.solution import Solution
    from graph_gemm_specialization.kernel import joined_linear
    solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
    record_model(out, solution)
    solution.decode_mode = 'eager'
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    saved, rows = {}, []
    projection = solution._joined_projection
    with torch.inference_mode():
        for case in cases:
            m = case['batch_size']
            if m == 8:
                continue
            g = case['new_tokens']
            for offset in (0, g//2-1, g-2):
                seen = []
                def observe(layer, x):
                    reference = projection(layer, x)
                    joined = joined_linear(x, solution._joined_weights[layer])
                    actual = (joined[..., :4608], joined[..., 4608:] + solution._joined_biases[layer])
                    checks = [compare(torch, r, y) for r, y in zip(reference, actual)]
                    filename = case['id']+'-p'+str(offset)+'-layer'+str(layer)+'.pt'
                    torch.save(dict(x=x.cpu().contiguous().view(torch.int32),
                                    reference=[r.cpu().contiguous().view(torch.int32) for r in reference],
                                    actual=[y.cpu().contiguous().view(torch.int32) for y in actual]), out/filename)
                    rows.append(dict(load=case['id'], offset=offset, layer=layer, checks=checks,
                                     raw=filename, sha256=sha(out/filename)))
                    write(out/'numerical.json', rows)
                    if not all(c['passed'] for c in checks):
                        raise ValueError('NUMERICAL_FAILURE: '+filename)
                    seen.append(x.clone())
                    return reference
                solution._joined_projection = observe
                prefixes = [p+r[:offset] for p, r in zip(case['prefixes'], case['reference_outputs'])]
                actual_tokens = solution.generate(prefixes, 2)
                if actual_tokens != [r[offset:offset+2] for r in case['reference_outputs']]:
                    raise ValueError('Control teacher-forced two-token failure')
                if len(seen) != 27:
                    raise ValueError('Expected all 27 actual joined inputs')
                if offset == 0 and m not in saved:
                    saved[m] = seen
        solution._joined_projection = projection
        # Warm-cache single-weight timings are avoided: each replay reads all 27
        # distinct original joined matrices (~1.7 GiB); both sides use same inputs.
        samples = []
        for m, xs in saved.items():
            graphs = {}
            for side in ('A', 'B'):
                def sequence():
                    if side == 'A':
                        return [projection(i, x) for i, x in enumerate(xs)]
                    results = []
                    for i, x in enumerate(xs):
                        joined = joined_linear(x, solution._joined_weights[i])
                        results.append((joined[..., :4608], joined[..., 4608:] + solution._joined_biases[i]))
                    return results
                for _ in range(3):
                    sequence()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = sequence()
                graphs[side] = (graph, outputs)
            for leg in ('A1', 'B1', 'B2', 'A2'):
                graph, outputs = graphs[leg[0]]
                for sample in range(5):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(8):
                        graph.replay()
                    end.record(); end.synchronize()
                    samples.append(dict(M=m, leg=leg, sample=sample, replays=8, matrices=27,
                                        us_per_projection=start.elapsed_time(end)*1000/(8*27)))
                    write(out/'kernel-samples.json', samples)
                # Captured tensor numerical gate, outside events, not just eager.
                for layer, (q, fc) in enumerate(outputs):
                    ref = projection(layer, xs[layer])
                    if not all(compare(torch, r, y)['passed'] for r, y in zip(ref, (q, fc))):
                        torch.save(dict(reference=ref, actual=(q, fc)), out/'graph-failure.pt')
                        raise ValueError('NUMERICAL_FAILURE: captured projection')
    return dict(passed=True, numerical_cases=len(rows), full_token='NOT_RUN',
                timing_scope='Graph replay event span / 27 projections; includes original bias add, not pure kernel time')


def bench(out, side, formal, torch, contest, candidate_entry='graph_gemm_specialization'):
    original_load, original_validate = contest.load_solution, contest.validate_outputs
    holder, slots, anchors, records = {}, {}, {}, []
    warmup, repeat = (3, 5) if formal else (1, 2)
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    entry = 'cross_module_gemm' if side == 'A' else candidate_entry
    def load(*args, **kwargs):
        solution = original_load(*args, **kwargs)
        holder['solution'] = solution
        record_model(out, solution)
        if candidate_entry == 'graph_gemm_b1_only':
            from graph_gemm_b1_common import observe_routes
            holder['routes'] = observe_routes(solution, side)
        # Count real Graph-construction projection paths; no timed replay hooks.
        project = solution._joined_projection
        calls = {1: 0, 4: 0, 8: 0}
        def observe(layer, x):
            calls[x.shape[0]] += 1
            return project(layer, x)
        solution._joined_projection = observe
        holder['calls'] = calls
        return solution
    def validate(value, batch, count):
        value = original_validate(value, batch, count)
        key = (batch, count)
        slot = slots.get(key, 0); slots[key] = slot+1
        if slot == 0:
            return value  # Benchmark validates reference before loading model.
        solution = holder['solution']
        diag = solution.diagnostics()
        if 'routes' in holder:
            write(out/'capture-routes.json', holder['routes'])
        check_progress(diag, 'C', batch, solution._request['prefix'], count)
        if not torch.isfinite(solution._last_logits).all():
            raise ValueError('NUMERICAL_FAILURE: nonfinite logits')
        case = next(c for c in cases if c['batch_size'] == batch and c['new_tokens'] == count)
        diag['graph_object_id'] = id(solution._graph)
        if slot == warmup:
            anchors[key] = (diag, dict(holder['calls']))
            if holder['calls'][batch] < 108:
                raise ValueError('Joined path absent in actual Graph construction')
        if slot > warmup:
            records.append(dict(load=case['id'], outputs=value, diagnostics=diag))
            write(out/'requests.json', records)
            if value != case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: full Token mismatch '+case['id'])
            anchor, call_counts = anchors[key]
            if any(diag[k] != anchor[k] for k in ('capture_count', 'kv_pointers', 'graph_object_id')):
                raise ValueError('Measured Graph/storage changed')
            if holder['calls'] != call_counts:
                raise ValueError('Measured request reconstructed projection Graph')
        return value
    contest.load_solution, contest.validate_outputs = load, validate
    sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry), '--warmup', str(warmup),
                '--repeat', str(repeat), '--output-root', str(out/'benchmark')]
    try:
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
    finally:
        contest.load_solution, contest.validate_outputs = original_load, original_validate
    if len(records) != 4*repeat:
        raise ValueError('Incomplete full Token/Graph evidence')
    if 'routes' in holder:
        from graph_gemm_b1_common import check_routes
        check_routes(holder['routes'], side)
    return dict(passed=True, full_token='PASS', measured_requests=len(records))


def main(args):
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    status = dict(passed=False, mode=args.mode)
    try:
        current = identity(); write(out/'identity.json', current)
        torch, contest, env = runtime(out)
        pin_native(args.native_so, out)
        if args.mode == 'kernel':
            result = kernel_screen(out, torch, contest)
        else:
            result = bench(out, args.side, args.mode == 'abba', torch, contest, args.candidate_entry)
        status.update(result)
    except BaseException as exc:
        status.update(error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(out/'status.json', status)
        record_compiled(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('kernel', 'screen', 'abba'), required=True)
    p.add_argument('--side', choices=('A', 'B'), default='B')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--native-so', type=Path, required=True)
    p.add_argument('--candidate-entry', choices=('graph_gemm_specialization','graph_gemm_b1_only'),
                   default='graph_gemm_specialization')
    main(p.parse_args())
