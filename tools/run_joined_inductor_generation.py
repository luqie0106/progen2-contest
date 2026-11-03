#!/usr/bin/env python3
"""Full-token gate then two independent A/B generation process pairs; no auto ABBA."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
LOAD = 'load3_b4_l32_g512'
POLICY = dict(load=LOAD, order=['A1', 'B1', 'A2', 'B2'], warmup=3, repeat=3,
              minimum_median_reduction_percent=1.0,
              rule='both paired process medians faster; pooled median reduction >=1%; exact tokens',
              formal_abba='manual continuation only', merge=False)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str))


def tokens(out):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from joined_gemm_inductor.solution import Solution
    from full_step_graph_common import check_progress
    from cross_module_gemm_worker import instrument_capture
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json')
    records = []
    instrument_capture(model, out, records, 'B', torch)
    rows = []
    for case in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']:
        value = model.generate(case['prefixes'], case['new_tokens'])
        diag = model.diagnostics()
        check_progress(diag, 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
        row = dict(load=case['id'], outputs=value, diagnostics=diag,
                   exact=value == case['reference_outputs'],
                   finite=bool(torch.isfinite(model._last_logits).all()))
        rows.append(row)
        write(out/'tokens.json', rows)
        if not row['exact'] or not row['finite']:
            write(out/'status.json', dict(status='NUMERICAL_FAILURE', full_tokens=False))
            raise RuntimeError('Full token gate failed: '+case['id'])
    write(out/'status.json', dict(status='TOKEN_GATE_PASS', full_tokens=True,
                                 loads=len(rows), metadata=model.metadata))


def execute(command, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.log').open('w') as log:
        code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError('Process failed; inspect '+str(folder/'run.log'))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    write(out/'policy.json', POLICY)  # Freeze before launching any measurement.
    write(out/'source.json', dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    execute([sys.executable, __file__, '--token-worker', '--out', str(out/'tokens')], out/'tokens')
    state = json.loads((out/'tokens/status.json').read_text())
    if not state.get('full_tokens') or state['loads'] != 4:
        raise RuntimeError('Full four-load token gate required')
    times = {}
    for leg in POLICY['order']:
        entry = 'cross_module_gemm' if leg[0] == 'A' else 'joined_gemm_inductor'
        folder = out/leg
        print('RUNNING '+leg, flush=True)
        execute([sys.executable, str(ROOT/'tools/benchmark_inference.py'),
                 '--submission', str(ROOT/entry), '--device', 'cuda:0',
                 '--warmup', str(POLICY['warmup']), '--repeat', str(POLICY['repeat']),
                 '--load', LOAD, '--output-root', str(folder/'benchmark')], folder)
        paths = list((folder/'benchmark').glob('*/result.json'))
        if len(paths) != 1:
            raise RuntimeError('Expected one benchmark result for '+leg)
        result = json.loads(paths[0].read_text())
        row = result['loads'][0]
        runs = row['runs']
        if (result['status'] != 'completed' or row['load_id'] != LOAD
                or len(runs) != POLICY['repeat']
                or any(not r['exact_match'] or r['same'] != r['total'] for r in runs)):
            write(out/'status.json', dict(status='NUMERICAL_FAILURE', leg=leg))
            raise RuntimeError('Benchmark completion/token gate failed: '+leg)
        times[leg] = [r['time_s'] for r in runs]
        write(out/'times.json', times)
    median = statistics.median
    reduction = 100*(1-median(times['B1']+times['B2'])/median(times['A1']+times['A2']))
    pairs = [median(times['B'+i]) < median(times['A'+i]) for i in ('1','2')]
    passed = all(pairs) and reduction >= POLICY['minimum_median_reduction_percent']
    write(out/'status.json', dict(status='POSITIVE_CANDIDATE' if passed else 'NO_GAIN',
                                 full_tokens=True, generation_screen_pass=passed,
                                 median_reduction_percent=reduction, pairs_positive=pairs,
                                 raw_seconds=times, formal_abba='NOT_RUN'))
    print((out/'status.json').read_text(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--token-worker', action='store_true')
    args = parser.parse_args()
    if args.token_worker:
        args.out.mkdir(parents=True, exist_ok=True)
        tokens(args.out)
    else:
        main(args.out.resolve())
