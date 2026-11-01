"""Validate returned Default-only artifacts; never declares a candidate GO."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def review(root):
    def read(name):
        return json.loads((root / name).read_text(encoding='utf-8'))
    manifest = read('manifest.json')
    if manifest['status'] != 'captured_default_only':
        raise ValueError('Capture did not complete')
    if [s['mode'] for s in manifest['stages']] != ['timing', 'trace'] or any(
            s.get('returncode') != 0 for s in manifest['stages']):
        raise ValueError('Stage identities or returncodes invalid')
    identities = [read(f'{mode}/identity.json') for mode in ('timing', 'trace')]
    if any(x['commit'] != manifest['commit'] or x['submission'] != manifest['submission']
           or x['status'] for x in identities):
        raise ValueError('Source/entry identity mismatch or dirty capture')
    layouts = read('timing/layouts.json')
    expected = {(load, f'transformer.h.{layer}.attn', phase)
                for load in ('load1_b1_l32_g256', 'load2_b8_l32_g256',
                             'load3_b4_l32_g512', 'load4_b4_l512_g64')
                for layer in (0, 13, 26) for phase in ('prefill', 'decode')}
    if len(layouts) != 24 or {tuple(x['key']) for x in layouts} != expected:
        raise ValueError('Missing/duplicate workload/layer/phase layouts')
    numerical = read('timing/default_numerical.json')
    if len(numerical) != 72 or {(tuple(x['key']), x['repeat']) for x in numerical} != {
            (key, repeat) for key in expected for repeat in range(3)}:
        raise ValueError('Incomplete Default repeat numerical observations')
    raw = read('timing/microbenchmark.json')
    repeats = identities[0]['repeat']
    if len(raw) != 24 * repeats * 4 or {
            (tuple(x['key']), x['repeat'], x['control'], x['operation']) for x in raw} != {
            (key, repeat, control, operation) for key in expected for repeat in range(repeats)
            for control in ('A', 'B') for operation in ('merge', 'linear')}:
        raise ValueError('Missing/duplicate paired timing samples')
    groups = defaultdict(list)
    for row in raw:
        if any(not math.isfinite(row[metric]) or row[metric] < 0 for metric in
               ('host_call_us', 'synchronized_wall_us', 'event_us')):
            raise ValueError('Nonfinite or negative timing sample')
        groups[(tuple(row['key']), row['operation'])].append(row)
    summaries = []
    for (key, operation), rows in sorted(groups.items()):
        metrics = {}
        for metric in ('host_call_us', 'synchronized_wall_us', 'event_us'):
            a = {r['repeat']: r[metric] for r in rows if r['control'] == 'A'}
            b = {r['repeat']: r[metric] for r in rows if r['control'] == 'B'}
            metrics[metric] = dict(default_median=median(a.values()),
                                   control_median=median(b.values()),
                                   paired_control_minus_default=[b[i]-a[i] for i in range(repeats)])
        summaries.append(dict(key=list(key), operation=operation, metrics=metrics))
    return dict(conclusion='NEED MORE EVIDENCE', candidate_tested=False,
                default_repeat_finite=all(r['finite'] for r in numerical),
                default_repeat_bitwise=all(r['differing_elements'] == 0 for r in numerical),
                layouts=layouts, timings=summaries,
                pending=['manual correlation/kernel/copy/allocation audit',
                         'actual rocBLAS parameters and solution inventory',
                         'candidate numerical and real-model paired A/B'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.run), indent=2))
