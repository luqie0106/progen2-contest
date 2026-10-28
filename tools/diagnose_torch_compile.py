#!/usr/bin/env python3
"""Separate full-model cold/reuse diagnostics; official Benchmark remains unchanged."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--repeat', type=int, default=2, help='Reuse calls after the first request per load')
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    if args.repeat < 1:
        p.error('--repeat must be positive')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer
    from torch_compile.core import environment, synchronize
    data = dict(environment(), purpose='compile_diagnostic_not_official_benchmark', status='running', loads=[])
    solution = None
    try:
        solution = contest.load_solution(ROOT / 'torch_compile', ROOT / 'progen2/checkpoints/progen2-medium',
                                         ROOT / 'progen2/tokenizer.json', args.device)
        data['configuration'] = solution.metadata
        tok = Tokenizer.from_file(str(ROOT / 'progen2/tokenizer.json'))
        cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
        session = solution.compile_session
        for load in cases:
            batch, length, tokens = (int(load[k]) for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
            prefixes = load['prefixes']
            contest.validate_prefixes(tok, prefixes, batch, length)
            reference = contest.validate_outputs(load['reference_outputs'], batch, tokens)
            row = dict(load_id=load['id'], batch=batch, prefix_tokens=length, new_tokens=tokens, calls=[])
            data['loads'].append(row)
            for index in range(args.repeat + 1):
                solution.reset()
                synchronize(args.device)
                before = len(session.events)
                old_breaks = sum(session.snapshot().get('dynamo_counter_delta', {}).get('graph_break', {}).values())
                start = time.perf_counter()
                outputs = solution.generate(prefixes, tokens)
                synchronize(args.device)
                elapsed = time.perf_counter() - start
                outputs = contest.validate_outputs(outputs, batch, tokens)
                same = sum(a == b for actual, expected in zip(outputs, reference) for a, b in zip(actual, expected))
                new_events = session.events[before:]
                recompiles = [e['is_recompile'] for e in new_events if e.get('is_recompile') is not None]
                new_breaks = sum(session.snapshot().get('dynamo_counter_delta', {}).get('graph_break', {}).values())
                call = dict(new_graph_breaks=new_breaks - old_breaks,
                            new_recompilation_events=sum(recompiles) if len(recompiles) == len(new_events) else None,
                            iteration=index, phase='first_request' if index == 0 else 'reuse_request',
                            elapsed_s=elapsed, new_backend_invocations=len(session.events) - before,
                            backend_compile_s=sum(e['duration_s'] for e in session.events[before:]),
                            same=same, total=batch * tokens, consistency_rate=same / (batch * tokens))
                row['calls'].append(call)
                print(json.dumps(dict(load_id=load['id'], **call)), flush=True)
                data['compile'] = session.snapshot()
                args.report.write_text(json.dumps(data, indent=2, default=str) + '\n')
            reuse = row['calls'][1:]
            row['reuse_mean_s'] = statistics.mean(c['elapsed_s'] for c in reuse)
            row['reuse_had_no_new_compilation'] = all(c['new_backend_invocations'] == 0 for c in reuse)
        data['status'] = 'completed'
    except BaseException:
        data['status'] = 'failed'
        data['traceback'] = traceback.format_exc()
        raise
    finally:
        if solution is not None:
            data['compile'] = solution.compile_session.snapshot()
        args.report.write_text(json.dumps(data, indent=2, default=str) + '\n')
        print(f"Diagnostic {data['status']}: {args.report}", flush=True)


if __name__ == '__main__':
    main()
