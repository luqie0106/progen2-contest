#!/usr/bin/env python3
"""One real-DCU local gate followed separately by unchanged full-Graph Benchmark."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import compare, sha, write, tensor_info

LOADS = ('load1_b1_l32_g256', 'load2_b8_l32_g256')


def identity():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Commit tracked source changes before hardware evidence collection')
    if git('branch', '--show-current') not in ('feat/cross-module-gemm', 'exp/cross-module-gemm-premerge'):
        raise ValueError('Expected isolated cross-module experiment or premerge branch')
    names = git('ls-files', '*.py', '*.cpp', '*.cu', '*.json').splitlines()
    # Record tracked runtime/test sources, not previously archived results.
    return dict(commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                base='e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f',
                sources={p: sha(ROOT/p) for p in names if not p.startswith(('docs/', 'reports/'))})


def runtime(out, *, allow_rocblas_trace=False):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    seed(torch)
    env = environment(torch)
    try:
        import triton
        env['triton'] = triton.__version__
    except ImportError:
        env['triton'] = None
    write(out/'environment.json', env)
    require_runtime(torch, env, allow_rocblas_trace=allow_rocblas_trace)
    if str(env['torch']).split('+')[0] != '2.4.1' or not str(env['hip']).startswith('6.1.25065'):
        raise ValueError('Require frozen Torch 2.4.1 / HIP 6.1.25065 runtime')
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Frozen native plans require gfx936')
    return torch, contest, env


def pin_verified_extension(gate, out):
    """Explicitly reuse the accepted .so; never invoke JIT for this opt-in run."""
    import importlib.util
    import os
    path = os.environ.get('PROGEN_MLP_NATIVE_SO')
    if not path:
        return
    path = Path(path).resolve()
    expected = json.loads((gate/'runtime.json').read_text())['extension_sha256']
    if sha(path) != expected:
        raise ValueError('Pinned extension differs from accepted Gate 1 binary')
    name = path.stem
    if name != 'progen_mlp_native_d9b8d6505cff':
        raise ValueError('Unexpected frozen extension module name')
    spec = importlib.util.spec_from_file_location(name, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    if sha(native.__file__) != expected:
        raise ValueError('Loaded extension differs from accepted Gate 1 binary')
    from mlp_native import runtime as native_runtime
    native_runtime.load_native = lambda: native
    sys.modules[name] = native
    write(out/'extension-pin.json', dict(path=str(Path(native.__file__).resolve()),
                                        sha256=expected, loader='direct verified artifact; no JIT'))
    print('EXTENSION_IDENTITY_PASS', str(path), expected, flush=True)


def record_model(out, solution):
    from mlp_native.runtime import load_native
    native = load_native()
    write(out/'runtime.json', dict(metadata=solution.metadata,
                                  native_library=str(native.library()), native_sha256=sha(native.library()),
                                  native_version=native.version(),
                                  extension_sha256=sha(native.__file__),
                                  tokenizer_sha256=sha(solution.tokenizer_path)))


def same_model(gate, out):
    previous = json.loads((gate/'runtime.json').read_text())
    actual = json.loads((out/'runtime.json').read_text())
    for key in ('native_sha256', 'native_version', 'extension_sha256', 'tokenizer_sha256'):
        if previous[key] != actual[key]:
            raise ValueError('Loaded model runtime identity differs: '+key)


def local_gate(out):
    torch, contest, env = runtime(out)
    write(out/'environment.json', env)
    from cross_module_gemm.solution import Solution
    from full_step_graph.solution import Solution as Control
    from cross_module_gemm.core import original_mlp_parts
    solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
    record_model(out, solution)
    solution.decode_mode = 'eager'  # Observer only: run the actual Control._step without Graph capture.
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    rows = []
    for case in cases:
        if case['id'] not in LOADS:
            continue
        for offset in (0, 127, 254):
            # Teacher-forced real public history; unchanged installed prefill creates real KV/LN inputs.
            prefixes = [p+r[:offset] for p, r in zip(case['prefixes'], case['reference_outputs'])]
            with torch.inference_mode():
                first = solution.generate(prefixes, 1)
                if first != [r[offset] for r in case['reference_outputs']]:
                    raise ValueError('Control prefill differs from public reference history')
                originals = []; observed = {}
                try:
                    for layer, block in enumerate(solution.blocks):
                        q_forward, mlp_decode = block.attn.qkv_proj.forward, block._mlp_decode
                        parts = original_mlp_parts(block)
                        originals.append((block, q_forward, mlp_decode))
                        def q_observer(x, layer=layer, forward=q_forward):
                            y = forward(x)
                            observed[layer] = (x, y)
                            return y
                        def mlp_observer(x, layer=layer, forward=mlp_decode, parts=parts):
                            ref_mlp = forward(x)
                            qx, ref_q = observed.pop(layer)
                            if x is not qx or x.data_ptr() != qx.data_ptr():
                                raise ValueError('Actual QKV and fc_in input identity differs')
                            ref_in = parts['fc_in'](x)
                            cand_q, cand_in = solution._joined_projection(layer, x)
                            cand_mlp = solution._joined_tail(layer, cand_in)
                            checks = {k: compare(torch, a, b) for k, a, b in
                                      [('qkv', ref_q, cand_q), ('fc_in', ref_in, cand_in),
                                       ('mlp', ref_mlp, cand_mlp)]}
                            name = case['id']+'-offset'+str(offset)+'-layer'+str(layer)
                            raw = dict(x=x.detach().cpu().contiguous().view(torch.int32))
                            for key, value in [('reference_qkv', ref_q), ('candidate_qkv', cand_q),
                                               ('reference_fc_in', ref_in), ('candidate_fc_in', cand_in),
                                               ('reference_mlp', ref_mlp), ('candidate_mlp', cand_mlp)]:
                                raw[key] = value.detach().cpu().contiguous().view(torch.int32)
                            path = out/(name+'.pt'); torch.save(raw, path)
                            rows.append(dict(load=case['id'], offset=offset, layer=layer,
                                             same_tensor_object=True, input=tensor_info(x),
                                             candidate_qkv=tensor_info(cand_q), candidate_fc_in=tensor_info(cand_in),
                                             checks=checks, raw=path.name, sha256=sha(path)))
                            write(out/'local-results.json', rows)
                            if not all(c['passed'] for c in checks.values()):
                                raise ValueError('NUMERICAL_FAILURE: '+name)
                            return ref_mlp
                        block.attn.qkv_proj.forward = q_observer
                        block._mlp_decode = mlp_observer
                    with solution._math():
                        Control._step(solution)
                finally:
                    for block, forward, decode in originals:
                        block.attn.qkv_proj.forward, block._mlp_decode = forward, decode
    if len(rows) != 162:
        raise ValueError('Incomplete actual-input gate')
    return dict(passed=True, cases=len(rows), checks=len(rows)*3,
                scope='actual control decode tensors; not full candidate Graph or Token acceptance')


def instrument_capture(solution, out, records, side, torch):
    capture = solution._capture
    def measured_capture():
        calls = dict(joined=0, tail=0, old_qkv=0, old_mlp=0)
        olds = []
        if side == 'B':
            projection, tail = solution._joined_projection, solution._joined_tail
            def joined(layer, x):
                calls['joined'] += 1
                return projection(layer, x)
            def final(layer, x):
                calls['tail'] += 1
                return tail(layer, x)
            def forbidden_qkv(*args, **kwargs):
                calls['old_qkv'] += 1
                raise ValueError('Old QKV executed during candidate Graph construction')
            def forbidden_mlp(*args, **kwargs):
                calls['old_mlp'] += 1
                raise ValueError('Old native fc_in executed during candidate Graph construction')
            solution._joined_projection, solution._joined_tail = joined, final
            for block in solution.blocks:
                olds.append((block, block.attn.qkv_proj.forward, block._mlp_decode))
                block.attn.qkv_proj.forward, block._mlp_decode = forbidden_qkv, forbidden_mlp
        torch.cuda.synchronize(); start = time.perf_counter()
        try:
            capture(); torch.cuda.synchronize()
        finally:
            if side == 'B':
                solution._joined_projection, solution._joined_tail = projection, tail
                for block, q, mlp in olds:
                    block.attn.qkv_proj.forward, block._mlp_decode = q, mlp
        record = dict(kind='capture', seconds=time.perf_counter()-start,
                      key=list(solution._key), calls=calls if side == 'B' else None)
        records.append(record); write(out/'diagnostics.json', records)
        if side == 'B' and calls != dict(joined=108, tail=108, old_qkv=0, old_mlp=0):
            raise ValueError('Expected 3 warmups + 1 capture of 27 joined blocks')
    solution._capture = measured_capture


def require_local(gate):
    current = identity()
    prerequisite = json.loads((gate/'status.json').read_text())
    if not prerequisite.get('passed') or prerequisite.get('mode') != 'local':
        raise ValueError('Require completed local numerical gate')
    if json.loads((gate/'identity.json').read_text()) != current:
        raise ValueError('Gate commit/source identity differs')
    # Raw evidence and frozen tolerance must still match before the next gate.
    rows = json.loads((gate/'local-results.json').read_text())
    expected = {(load, offset, layer) for load in LOADS for offset in (0,127,254) for layer in range(27)}
    if len(rows) != 162 or {(r['load'],r['offset'],r['layer']) for r in rows} != expected:
        raise ValueError('Incomplete local gate coverage')
    for row in rows:
        if (not row['same_tensor_object'] or set(row['checks']) != {'qkv', 'fc_in', 'mlp'}
                or sha(gate/row['raw']) != row['sha256'] or not all(x['passed'] and x['finite'] and x['rtol'] == 1e-4 and x['atol'] == 1e-5 for x in row['checks'].values())):
            raise ValueError('Local gate raw evidence invalid')
    return current


def same_environment(gate, env):
    previous = json.loads((gate/'environment.json').read_text())
    for key in ('torch', 'hip', 'arch', 'precision', 'tunable', 'triton', 'loaded_libraries'):
        if previous.get(key) != env.get(key):
            raise ValueError('Gate environment differs: '+key)


def token_gate(out, gate):
    require_local(gate)
    torch, contest, env = runtime(out)
    write(out/'environment.json', env)
    same_environment(gate, env)
    from cross_module_gemm.solution import Solution
    from full_step_graph_common import check_progress
    solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
    record_model(out, solution)
    same_model(gate, out)
    records = []; outputs = []
    instrument_capture(solution, out, records, 'B', torch)
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    for case in cases:
        contest.validate_prefixes(solution.tokenizer, case['prefixes'], case['batch_size'], case['prefix_tokens'])
        solution.reset()
        value = contest.validate_outputs(solution.generate(case['prefixes'], case['new_tokens']),
                                         case['batch_size'], case['new_tokens'])
        diag = solution.diagnostics()
        check_progress(diag, 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
        finite = bool(torch.isfinite(solution._last_logits).all())
        exact = value == case['reference_outputs']
        outputs.append(dict(load=case['id'], outputs=value, diagnostics=diag,
                            exact_match=exact, finite_last_logits=finite))
        write(out/'tokens.json', outputs)
        if not exact or not finite:
            raise ValueError('TOKEN_FAILURE: '+case['id'])
    if len(outputs) != 4:
        raise ValueError('Incomplete four-load full Token gate')
    return dict(passed=True, loads=4, full_tokens=True, graph=True)


def require_tokens(tokens, current):
    state = json.loads((tokens/'status.json').read_text())
    if (state.get('passed') is not True or state.get('mode') != 'tokens'
            or state.get('loads') != 4 or not state.get('graph')):
        raise ValueError('Require completed full Token/Graph gate before any timing')
    if json.loads((tokens/'identity.json').read_text()) != current:
        raise ValueError('Token gate source identity differs')
    rows = json.loads((tokens/'tokens.json').read_text())
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    if len(rows) != 4 or [r['load'] for r in rows] != [c['id'] for c in cases]:
        raise ValueError('Incomplete full Token coverage')
    from full_step_graph_common import check_progress
    for row, case in zip(rows, cases):
        if row['outputs'] != case['reference_outputs'] or not row['exact_match'] or not row['finite_last_logits']:
            raise ValueError('Invalid full Token evidence')
        check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    captures = json.loads((tokens/'diagnostics.json').read_text())
    if len(captures) != 4 or any(r['calls'] != dict(joined=108, tail=108, old_qkv=0, old_mlp=0) for r in captures):
        raise ValueError('Candidate Graph path not proved for all four loads')


def screen(out, side, gate, tokens, formal=False):
    if formal:
        from cross_module_gemm_abba import prerequisite
        prerequisite(gate.parent)
    else:
        current = require_local(gate)
        require_tokens(tokens, current)
    warmup, repeat = (3, 5) if formal else (1, 2)
    torch, contest, env = runtime(out)
    write(out/'environment.json', env)
    same_environment(gate, env)
    same_environment(tokens, env)
    pin_verified_extension(gate, out)
    import runpy
    entry = 'full_step_graph' if side == 'A' else 'cross_module_gemm'
    original_load, original_validate = contest.load_solution, contest.validate_outputs
    holder = {}; records = []

    def load(*args, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        solution = original_load(*args, **kwargs)
        torch.cuda.synchronize()
        holder['solution'] = solution
        write(out/'setup.json', dict(seconds=time.perf_counter()-start, metadata=solution.metadata,
                                     allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                                     peak_allocated=torch.cuda.max_memory_allocated()))
        record_model(out, solution)
        same_model(gate, out)
        same_model(tokens, out)
        instrument_capture(solution, out, records, side, torch)
        torch.cuda.reset_peak_memory_stats()
        return solution

    validation_slots = {}
    warmup_graphs = {}
    def validate(value, batch, count):
        key = (batch, count)
        slot = validation_slots.get(key, 0)
        validation_slots[key] = slot + 1
        value = original_validate(value, batch, count)
        # Benchmark also validates stored references before loading the solution.
        if slot == 0:
            return value
        solution = holder['solution']
        diag = solution.diagnostics()
        if not bool(torch.isfinite(solution._last_logits).all()):
            raise ValueError('NUMERICAL_FAILURE: nonfinite logits')
        from full_step_graph_common import check_progress
        check_progress(diag, 'C', batch, solution._request['prefix'], count)
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        case = next(c for c in cases if c['batch_size'] == batch and c['new_tokens'] == count)
        if slot >= warmup+1 and value != case['reference_outputs']:
            raise ValueError('TOKEN_FAILURE: stop immediately on fixed-input mismatch')
        diag['graph_object_id'] = id(solution._graph)
        if slot == warmup:
            warmup_graphs[key] = diag
        if slot > warmup:
            for field in ('capture_count', 'kv_pointers', 'graph_object_id'):
                if diag[field] != warmup_graphs[key][field]:
                    raise ValueError('Measured recapture or storage change: '+field)
        records.append(dict(kind='request', load=case['id'], phase='warmup' if slot<=warmup else 'measured',
                            outputs=value, diagnostics=diag,
                            allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                            peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved()))
        write(out/'diagnostics.json', records)
        return value

    contest.load_solution, contest.validate_outputs = load, validate
    try:
        sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry), '--device', 'cuda:0',
                    '--warmup', str(warmup), '--repeat', str(repeat), '--output-root', str(out/'benchmark')]
        if not formal:
            for name in LOADS:
                sys.argv += ['--load', name]
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
        results = list((out/'benchmark').glob('*/result.json'))
        if len(results) != 1:
            raise ValueError('Require exactly this run Benchmark result')
        result = json.loads(results[0].read_text())
        # Existing Benchmark stores consistency; independently require exact output equality for every measured request.
        for case in result['loads']:
            if len(case['runs']) != repeat:
                raise ValueError('Incomplete screen')
            for sample in case['runs']:
                if not sample['exact_match'] or sample['same'] != sample['total']:
                    raise ValueError('TOKEN_FAILURE: screen mismatch')
        return dict(passed=True, side=side, benchmark=str(results[0]), formal_abba=formal,
                    gemm_device_time='UNAVAILABLE: no profiler in timing screen')
    finally:
        contest.load_solution, contest.validate_outputs = original_load, original_validate


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('local', 'tokens', 'screen', 'abba'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--side', choices=('A', 'B'))
    p.add_argument('--gate', type=Path)
    p.add_argument('--tokens', type=Path)
    p.add_argument('--exclusive-window', action='store_true', required=True,
                   help='Operator confirms the DCU is exclusively reserved for this run')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        write(args.out/'identity.json', identity())
        if args.mode == 'local':
            result = local_gate(args.out)
        elif args.mode == 'tokens':
            if not args.gate:
                raise ValueError('Token gate requires --gate')
            result = token_gate(args.out, args.gate)
        else:
            if not args.side or not args.gate or not args.tokens:
                raise ValueError('Screen requires --side, --gate and --tokens')
            result = screen(args.out, args.side, args.gate, args.tokens, formal=args.mode=='abba')
        if identity() != json.loads((args.out/'identity.json').read_text()):
            raise ValueError('Source identity changed during execution')
        write(args.out/'status.json', dict(result, mode=args.mode, exit_code=0))
    except BaseException as exc:
        write(args.out/'status.json', dict(passed=False, mode=args.mode, exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1, error=str(exc), traceback=traceback.format_exc()))
        raise
