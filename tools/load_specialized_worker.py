#!/usr/bin/env python3
"""Real DCU Token/Graph gate or unchanged Benchmark, one process per leg."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import write
from cross_module_gemm_worker import runtime, record_model, instrument_capture
from full_step_graph_common import check_progress


def read(path):
    return json.loads(path.read_text())


def check_request(solution, case, candidate, records, out, value, phase):
    import torch
    diag = solution.diagnostics()
    b, p, g = (case[k] for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
    check_progress(diag, 'C', b, p, g)
    if not bool(torch.isfinite(solution._last_logits).all()):
        raise ValueError('Nonfinite final logits')
    diag['decode_graph_id'] = id(solution._graph)
    if candidate:
        from load_specialized_execution.solution import select_plan
        graph = select_plan((b, p, g), solution.plan_mask).startswith('prefill-graph')
        if graph:
            if (not diag['prefill_graph_present'] or diag['prefill_replay_calls'] != 1
                    or diag['prefill_forward_calls'] not in (0, 4)):
                raise ValueError('Prefill capture/replay path differs')
        elif diag['prefill_forward_calls'] != 1 or diag['prefill_replay_calls'] != 0:
            raise ValueError('Original prefill path differs')
    records.append(dict(kind='request', load=case['id'], phase=phase,
                        outputs=value, diagnostics=diag))
    write(out/'diagnostics.json', records)
    return diag


def stable(before, after, candidate):
    fields = ['capture_count', 'kv_pointers', 'decode_graph_id']
    if candidate:
        fields += ['prefill_capture_count', 'prefill_graph_id']
        if after['plan'].startswith('prefill-graph') and after['prefill_forward_calls'] != 0:
            raise ValueError('Python prefill executed instead of Graph reuse')
    if any(before[k] != after[k] for k in fields):
        raise ValueError('Graph/storage changed within one shape')


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    try:
        torch, contest, _ = runtime(out)
        cases = read(ROOT/'public_test_data/public_cases.json')['loads']
        candidate = args.side == 'B'
        entry = 'load_specialized_execution' if candidate else 'cross_module_gemm'
        records = []
        if args.mode == 'tokens':
            solution = contest.load_solution(ROOT/entry, ROOT/'progen2/checkpoints/progen2-medium',
                                             ROOT/'progen2/tokenizer.json', 'cuda:0')
            record_model(out, solution)
            # Both sides retain joined decode; reuse its real-path observer.
            instrument_capture(solution, out, records, 'B', torch)
            outputs = []
            # Return to Load 1 after Load 4: exercise eviction and recapture too.
            for case in cases + cases[:1]:
                anchor = None
                for phase in ('public-first', 'warmup-other-input', 'public-replay'):
                    prefixes = case['warmup_prefixes'] if phase == 'warmup-other-input' else case['prefixes']
                    contest.validate_prefixes(solution.tokenizer, prefixes,
                                              case['batch_size'], case['prefix_tokens'])
                    # Deliberately no caller reset: inherited request independence.
                    value = contest.validate_outputs(solution.generate(prefixes, case['new_tokens']),
                                                     case['batch_size'], case['new_tokens'])
                    diag = check_request(solution, case, candidate, records, out, value, phase)
                    if phase != 'warmup-other-input' and value != case['reference_outputs']:
                        raise ValueError('TOKEN_FAILURE: '+case['id'])
                    if anchor is not None:
                        stable(anchor, diag, candidate)
                    anchor = diag
                    outputs.append(dict(load=case['id'], phase=phase, outputs=value))
                    write(out/'tokens.json', outputs)
            # Candidate warmup inputs must also agree with the same control run.
            if args.control and outputs != read(args.control/'tokens.json'):
                raise ValueError('Candidate/control full lifecycle outputs differ')
            result = dict(passed=True, full_token_loads=4, lifecycle_requests=len(outputs), graph=True)
        else:
            original_load, original_validate = contest.load_solution, contest.validate_outputs
            holder = {}; slots = {}; anchors = {}
            def load(*a, **kw):
                solution = original_load(*a, **kw)
                holder['solution'] = solution
                record_model(out, solution)
                instrument_capture(solution, out, records, 'B', torch)
                return solution
            def validate(value, batch, count):
                value = original_validate(value, batch, count)
                key = (batch, count)
                slot = slots.get(key, 0); slots[key] = slot + 1
                if slot == 0:  # Benchmark validates references before generation.
                    return value
                case = next(c for c in cases if (c['batch_size'], c['new_tokens']) == key)
                phase = 'warmup' if slot <= args.warmup else 'measured'
                diag = check_request(holder['solution'], case, candidate, records, out, value, phase)
                if phase == 'measured' and value != case['reference_outputs']:
                    raise ValueError('TOKEN_FAILURE: '+case['id'])
                if key in anchors:
                    stable(anchors[key], diag, candidate)
                anchors[key] = diag
                return value
            contest.load_solution, contest.validate_outputs = load, validate
            sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry), '--device', 'cuda:0',
                        '--warmup', str(args.warmup), '--repeat', str(args.repeat),
                        '--output-root', str(out/'benchmark')]
            try:
                runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
            finally:
                contest.load_solution, contest.validate_outputs = original_load, original_validate
            paths = list((out/'benchmark').glob('*/result.json'))
            if len(paths) != 1:
                raise ValueError('Expected exactly this leg result')
            raw = read(paths[0])
            if (raw['status'] != 'completed' or len(raw['loads']) != 4
                    or any(len(row['runs']) != args.repeat or
                           any(not r['exact_match'] for r in row['runs']) for row in raw['loads'])):
                raise ValueError('Incomplete or mismatched Benchmark')
            result = dict(passed=True, benchmark=str(paths[0]))
        write(out/'status.json', dict(result, mode=args.mode, side=args.side, exit_code=0))
    except BaseException as exc:
        write(out/'status.json', dict(passed=False, exit_code=1, error=str(exc),
                                      traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('tokens', 'benchmark'), required=True)
    parser.add_argument('--side', choices=('A', 'B'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=2)
    main(parser.parse_args())
