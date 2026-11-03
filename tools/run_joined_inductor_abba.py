#!/usr/bin/env python3
"""Four-load A1/B1/B2/A2 after successful joined GEMM generation screen."""
import argparse
import json
import math
from pathlib import Path
import runpy
import statistics as S
import subprocess
import sys

from run_joined_inductor_generation import ROOT, execute, write

POLICY = dict(order=['A1','B1','B2','A2'], warmup=3, repeat=5,
              loads='all-four-official', minimum_reduction_percent=1.0,
              rule='each load: pooled median >=1% lower; both paired process medians lower; max(B)<min(A)',
              retries=False, merge=False)


def worker(out, side):
    import public_test as contest
    import torch
    from full_step_graph_common import check_progress
    load, validate = contest.load_solution, contest.validate_outputs
    holder = {}; anchors = {}; records = []; slots = {}
    def load_observed(*args, **kwargs):
        solution = load(*args, **kwargs)
        holder['solution'] = solution
        return solution
    def validate_observed(value, batch, count):
        value = validate(value, batch, count)
        slot_key = (batch, count)
        slot = slots.get(slot_key, 0)
        slots[slot_key] = slot + 1
        if slot == 0:
            return value  # first validation per workload is the stored reference
        solution = holder['solution']
        diag = solution.diagnostics()
        check_progress(diag, 'C', batch, solution._request['prefix'], count)
        key = (batch, solution._request['prefix'], count)
        stable = (diag['capture_count'], diag['kv_pointers'], id(solution._graph))
        if key in anchors and anchors[key] != stable:
            raise RuntimeError('Recapture or KV change within a workload')
        anchors[key] = stable
        if not bool(torch.isfinite(solution._last_logits).all()):
            raise RuntimeError('Nonfinite logits')
        records.append(dict(key=key, diagnostics=diag))
        write(out/'diagnostics.json', records)
        return value
    contest.load_solution, contest.validate_outputs = load_observed, validate_observed
    entry = 'cross_module_gemm' if side == 'A' else 'joined_gemm_inductor'
    sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry),
                '--device', 'cuda:0', '--warmup', '3', '--repeat', '5',
                '--output-root', str(out/'benchmark')]
    runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')


def main(out, gate):
    status = json.loads((gate/'status.json').read_text())
    tokens = json.loads((gate/'tokens/tokens.json').read_text())
    if (not status.get('generation_screen_pass') or not status.get('full_tokens')
            or len(tokens) != 4 or any(not r['exact'] or not r['finite'] for r in tokens)):
        raise RuntimeError('Require successful full token and generation screen')
    previous = json.loads((gate/'source.json').read_text())['commit']
    changes = subprocess.check_output(['git','diff','--name-only',previous,'HEAD','--',
                '*.py','*.cpp','*.cu'], cwd=ROOT, text=True).splitlines()
    if any(p != 'tools/run_joined_inductor_abba.py' for p in changes):
        raise RuntimeError('Runtime changed since screen; repeat token gate')
    out.mkdir(parents=True, exist_ok=True)
    write(out/'policy.json', POLICY)
    write(out/'source.json', dict(commit=subprocess.check_output(
        ['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(), screen=str(gate)))
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    times = {c['id']: {} for c in cases}
    for leg in POLICY['order']:
        print('RUNNING '+leg, flush=True)
        folder = out/leg
        execute([sys.executable, __file__, '--worker', leg[0], '--out', str(folder)], folder)
        paths = list((folder/'benchmark').glob('*/result.json'))
        if len(paths) != 1:
            raise RuntimeError('Expected exactly one benchmark result')
        result = json.loads(paths[0].read_text())
        if result['status'] != 'completed' or [r['load_id'] for r in result['loads']] != list(times):
            raise RuntimeError('Incomplete four-load benchmark')
        for row in result['loads']:
            if len(row['runs']) != 5 or any(not r['exact_match'] or r['same'] != r['total'] for r in row['runs']):
                write(out/'status.json', dict(status='NUMERICAL_FAILURE', leg=leg))
                raise RuntimeError('Full token mismatch')
            values = [r['time_s'] for r in row['runs']]
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise RuntimeError('Invalid timing')
            times[row['load_id']][leg] = values
        write(out/'times.json', times)
    rows = []
    for load, legs in times.items():
        a,b = legs['A1']+legs['A2'], legs['B1']+legs['B2']
        reduction = 100*(1-S.median(b)/S.median(a))
        paired = all(S.median(legs['B'+i]) < S.median(legs['A'+i]) for i in ('1','2'))
        separated = max(b)<min(a)
        rows.append(dict(load=load, reduction_percent=reduction, paired=paired,
                         separated=separated, raw_seconds=legs,
                         passed=reduction>=1 and paired and separated))
    write(out/'status.json', dict(status='POSITIVE_CANDIDATE' if all(r['passed'] for r in rows) else 'NO_GAIN',
                                 formal_abba='PASS' if all(r['passed'] for r in rows) else 'FAIL',
                                 loads=rows, merged=False))
    print((out/'status.json').read_text(), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--screen', type=Path)
    p.add_argument('--worker', choices=['A','B'])
    args=p.parse_args()
    if args.worker:
        worker(args.out.resolve(), args.worker)
    else:
        if args.screen is None: p.error('--screen required')
        main(args.out.resolve(), args.screen.resolve())
