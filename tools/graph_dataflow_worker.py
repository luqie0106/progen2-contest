#!/usr/bin/env python3
"""One-candidate DCU gates or unchanged Benchmark; no profiling or retry."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import write
from cross_module_gemm_worker import runtime, record_model
from full_step_graph_common import check_progress


def kernel_gate(solution, out, torch):
    from full_step_graph.kernel import apply_joint_position
    from graph_dataflow_fusion.kernel import apply_rope_cache
    rows = []
    with torch.inference_mode():
        for batch, capacity in ((1, 288), (8, 288), (4, 544), (4, 576)):
            packed = torch.randn((batch, 1, 7*solution.width), device=solution.device)
            q, v, k = packed[..., :3*solution.width].split(solution.width, dim=-1)
            shape = (batch, 1, solution.heads, solution.head_width)
            q, v, k = (t.view(shape) for t in (q, v, k))
            position = torch.zeros((), device=solution.device, dtype=torch.long)
            ck = torch.zeros((batch, solution.heads, capacity, solution.head_width), device=solution.device)
            cv = torch.zeros_like(ck)
            apply_rope_cache(q, k, v, solution.sin, solution.cos, position, ck, cv)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = apply_rope_cache(q, k, v, solution.sin, solution.cos, position, ck, cv)
            for pos in (0, 31, capacity-2, capacity-1):
                position.fill_(pos)
                expected_q, expected_k = apply_joint_position(q, k, solution.sin, solution.cos, position)
                for mode in ('eager', 'graph'):
                    ck.fill_(17); cv.fill_(-19)
                    ref_k = ck.clone(); ref_v = cv.clone()
                    ref_k.index_copy_(2, position.view(1), expected_k.transpose(1, 2))
                    ref_v.index_copy_(2, position.view(1), v.transpose(1, 2))
                    if mode == 'eager':
                        actual_q = apply_rope_cache(q, k, v, solution.sin, solution.cos, position, ck, cv)
                    else:
                        graph.replay(); actual_q = captured
                    checks = [torch.equal(a.view(torch.int32), b.view(torch.int32))
                              for a, b in ((actual_q, expected_q), (ck, ref_k), (cv, ref_v))]
                    rows.append(dict(batch=batch, capacity=capacity, position=pos, mode=mode,
                                     bitwise_q_k_v=checks))
                    write(out/'kernel.json', rows)
                    if not all(checks):
                        torch.save(dict(packed=packed, expected=(expected_q, ref_k, ref_v),
                                        actual=(actual_q, ck, cv)), out/'kernel-failure.pt')
                        raise ValueError('RoPE/cache bitwise failure')


def observe(solution, out, torch):
    records = []
    generate = solution.generate
    def checked(prefixes, count):
        value = generate(prefixes, count)
        diag = solution.diagnostics()
        check_progress(diag, 'C', len(prefixes), solution._request['prefix'], count)
        if not torch.isfinite(solution._last_logits).all():
            raise ValueError('Nonfinite logits')
        records.append(dict(diagnostics=diag, outputs=value))
        write(out/'requests.json', records)
        return value
    solution.generate = checked
    return records


def main(args, entries=('cross_module_gemm', 'graph_dataflow_fusion'), extra_sources=(), setup=None):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    status = dict(passed=False, mode=args.mode)
    try:
        paths = ['cross_module_gemm/core.py', 'cross_module_gemm/solution.py',
                 'full_step_graph/solution.py', 'full_step_graph/kernel.py',
                 'attention_rope_layout/kernel.py', 'graph_dataflow_fusion/kernel.py',
                 'graph_dataflow_fusion/solution.py', 'tools/graph_dataflow_worker.py',
                 'tools/run_graph_dataflow.py', 'tools/benchmark_inference.py', 'public_test.py']
        write(out/'identity.json', dict(commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip(),
              sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in [*paths, *extra_sources]}))
        torch, contest, env = runtime(out)
        if setup is not None:
            setup(out)
        if args.mode == 'gate':
            from graph_dataflow_fusion.solution import Solution
            solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
            record_model(out, solution)
            kernel_gate(solution, out, torch)
            cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
            # Compare real joined-projection inputs, including every layer, outside capture.
            direct = solution._rope_cache
            numerical = []
            def actual_input(q, k, v, sin, cos, pos, ck, cv):
                from full_step_graph.kernel import apply_joint_position
                expected_q, expected_k = apply_joint_position(q, k, sin, cos, pos)
                ref_k, ref_v = ck.clone(), cv.clone()
                ref_k.index_copy_(2, pos.view(1), expected_k.transpose(1, 2))
                ref_v.index_copy_(2, pos.view(1), v.transpose(1, 2))
                actual = direct(q, k, v, sin, cos, pos, ck, cv)
                checks = [torch.equal(a.view(torch.int32), b.view(torch.int32))
                          for a, b in ((actual, expected_q), (ck, ref_k), (cv, ref_v))]
                numerical.append(checks)
                write(out/'actual-input.json', numerical)
                if not all(checks):
                    torch.save(dict(q=q, k=k, v=v, position=pos,
                                    expected=(expected_q, ref_k, ref_v), actual=(actual, ck, cv)),
                               out/'actual-input-failure.pt')
                    raise ValueError('Actual decode input bitwise failure')
                return actual
            solution.decode_mode = 'eager'
            solution._rope_cache = actual_input
            for case in cases:
                if solution.generate(case['prefixes'], 2) != [r[:2] for r in case['reference_outputs']]:
                    raise ValueError('Actual-input two-token failure')
            if len(numerical) != 108:
                raise ValueError('Incomplete actual-input gate')
            solution._rope_cache = direct
            solution.decode_mode = 'graph'
            # The eager gate used smaller capacities; discard only its allocations.
            solution._key = None
            observe(solution, out, torch)
            for case in cases:
                value = solution.generate(case['prefixes'], case['new_tokens'])
                if value != case['reference_outputs']:
                    raise ValueError('Full Token failure: '+case['id'])
            # Same shape, alternate real input, then original input: replay isolation.
            for case in cases:
                solution.generate(case['warmup_prefixes'], case['new_tokens'])
                if solution.generate(case['prefixes'], case['new_tokens']) != case['reference_outputs']:
                    raise ValueError('Request independence failure: '+case['id'])
        else:
            original = contest.load_solution
            validate = contest.validate_outputs
            holder = {}; stable = {}; records = []; slots = {}
            def load(*a, **kw):
                solution = original(*a, **kw)
                record_model(out, solution)
                holder['solution'] = solution
                # cache_hook is called on JIT specialization cache misses, before
                # compile, including versions that bind compile to each instance.
                from triton.runtime.jit import JITFunction
                previous_hook = JITFunction.cache_hook
                active = {'measured': False}
                def guard(*args, **kwargs):
                    if active['measured']:
                        raise ValueError('Triton compilation inside measured generate')
                    if previous_hook is not None:
                        return previous_hook(*args, **kwargs)
                    return None
                JITFunction.cache_hook = guard
                write(out/'compile-guard.json', dict(mechanism='JITFunction.cache_hook',
                                                     measured_cache_miss='FAIL'))
                generate = solution.generate
                warmups = 1 if args.mode == 'screen' else 3
                def no_measured_compile(prefixes, count):
                    active['measured'] = slots.get((len(prefixes), count), 0) > warmups
                    try:
                        return generate(prefixes, count)
                    finally:
                        active['measured'] = False
                solution.generate = no_measured_compile
                return solution
            def checked(value, batch, count):
                value = validate(value, batch, count)
                key = (batch, count)
                slot = slots.get(key, 0)
                slots[key] = slot + 1
                if slot == 0:
                    return value
                solution = holder['solution']
                # Benchmark calls this only after stopping its unchanged timer.
                diag = solution.diagnostics()
                check_progress(diag, 'C', batch, solution._request['prefix'], count)
                if not bool(torch.isfinite(solution._last_logits).all()):
                    raise ValueError('Nonfinite logits')
                key = tuple(solution._key)
                identity = (id(solution._graph), solution._capture_count, tuple(diag['kv_pointers']))
                if key in stable and stable[key] != identity:
                    raise ValueError('Recapture/storage change in repeated workload')
                stable[key] = identity
                records.append(dict(diagnostics=diag, outputs=value))
                write(out/'requests.json', records)
                return value
            contest.load_solution = load
            contest.validate_outputs = checked
            entry = entries[0] if args.side == 'A' else entries[1]
            warmup, repeat = (1, 2) if args.mode == 'screen' else (3, 5)
            sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry), '--device', 'cuda:0',
                        '--warmup', str(warmup), '--repeat', str(repeat), '--output-root', str(out/'benchmark')]
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
            paths = list((out/'benchmark').glob('*/result.json'))
            if len(paths) != 1:
                raise ValueError('Missing unique Benchmark result')
            result = json.loads(paths[0].read_text())
            if result['status'] != 'completed' or len(result['loads']) != 4:
                raise ValueError('Incomplete Benchmark')
            if any(not r['exact_match'] for load in result['loads'] for r in load['runs']):
                raise ValueError('Measured Token failure')
        status['passed'] = True
    except BaseException as exc:
        status['error'] = str(exc)
        if 'Token failure' in str(exc) or 'Nonfinite logits' in str(exc):
            status['failure_kind'] = 'NUMERICAL_FAILURE'
        raise
    finally:
        write(out/'status.json', status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('gate', 'screen', 'abba'), required=True)
    p.add_argument('--side', choices=('A', 'B'), default='B')
    main(p.parse_args())
