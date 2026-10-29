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
from compile_recording import CompileRecorder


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
    recorder = None
    try:
        solution = contest.load_solution(ROOT / 'torch_compile', ROOT / 'progen2/checkpoints/progen2-medium',
                                         ROOT / 'progen2/tokenizer.json', args.device)
        data['configuration'] = solution.metadata
        tok = Tokenizer.from_file(str(ROOT / 'progen2/tokenizer.json'))
        cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
        session = solution.compile_session
        recorder = CompileRecorder(solution)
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
                ticket = recorder.begin(load['id'], 'first_request' if index == 0 else 'reuse_request', index)
                start = time.perf_counter()
                outputs = solution.generate(prefixes, tokens)
                synchronize(args.device)
                elapsed = time.perf_counter() - start
                outputs = contest.validate_outputs(outputs, batch, tokens)
                same = sum(a == b for actual, expected in zip(outputs, reference) for a, b in zip(actual, expected))
                call = recorder.finish(ticket, elapsed_s=elapsed)
                call.update(same=same, total=batch * tokens, consistency_rate=same / (batch * tokens))
                data['compile_recording'] = recorder.summary()
                row['calls'].append(call)
                print(json.dumps(dict(load_id=load['id'], **call)), flush=True)
                data['compile'] = session.snapshot()
                args.report.write_text(json.dumps(data, indent=2, default=str) + '\n')
            reuse = row['calls'][1:]
            row['reuse_mean_s'] = statistics.mean(c['elapsed_s'] for c in reuse)
            row['reuse_had_no_new_compilation'] = all(c['new_backend_invocations'] == 0 for c in reuse)
        data['status'] = 'completed'
    except BaseException as exc:
        if recorder is not None:
            recorder.finish_pending(error=exc)
            data['compile_recording'] = recorder.summary()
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
