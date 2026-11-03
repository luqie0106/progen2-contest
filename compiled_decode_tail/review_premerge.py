"""Offline recheck of this premerge session's saved outputs and timings."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from full_step_graph_common import check_progress


def read(path):
    return json.loads(path.read_text())


def review(out):
    identity = read(out/'identity.json')
    if identity['branch'] != 'exp/compiled-tail-premerge' or identity['tracked_changes']:
        raise ValueError('Unexpected branch or tracked changes')
    stages = ['tokens-A', 'tokens-C', 'screen-A', 'screen-C']
    processes = read(out/'processes.json')
    if [p['stage'] for p in processes] != stages or any(p['exit_code'] for p in processes):
        raise ValueError('Incomplete or failed stages')
    cases = read(out/'cases.json')['loads']
    env0 = read(out/stages[0]/'environment-before.json')
    runtime0 = read(out/stages[0]/'runtime.json')
    ext0 = read(out/stages[0]/'native-extension.json')['sha256']
    for name in stages:
        env, rt = read(out/name/'environment-before.json'), read(out/name/'runtime.json')
        if any(env[k] != env0[k] for k in ('torch','hip','arch','precision','tunable','env')):
            raise ValueError('Runtime environment differs: '+name)
        if rt['native'] != runtime0['native'] or read(out/name/'native-extension.json')['sha256'] != ext0:
            raise ValueError('Native binary identity differs: '+name)
        if any(rt[k] != runtime0[k] for k in ('assets','tokenizer_sha256','model_source_sha256')):
            raise ValueError('Model identity differs: '+name)
        progress = read(out/name/'observed-progression.json')
        if not progress:
            raise ValueError('Missing Graph progression: '+name)
        for d in progress:
            r = d['request']
            check_progress(d, 'C', r['batch'], r['prefix'], r['generated'])
    for name in ('tokens-A','tokens-C'):
        rows = read(out/name/'outputs.json')
        if len(rows) != len(cases):
            raise ValueError('Incomplete full-token stage')
        for row, case in zip(rows, cases):
            if row['load'] != case['id'] or row['outputs'] != case['reference_outputs']:
                raise ValueError('Full-token mismatch: '+name)
    a, c = (read(out/name/'lifecycle.json') for name in ('tokens-A','tokens-C'))
    if len(a) != 5 or len(c) != 5 or any(x['outputs'] != y['outputs'] for x,y in zip(a,c)):
        raise ValueError('Lifecycle mismatch')
    times = {case['id']: {} for case in cases}
    for name in ('screen-A','screen-C'):
        paths = list((out/name/'raw').glob('*/result.json'))
        if len(paths) != 1:
            raise ValueError('Missing unique benchmark: '+name)
        data = read(paths[0])
        if data['status'] != 'completed' or data['git_commit'] != identity['head'] or len(data['loads']) != len(cases):
            raise ValueError('Benchmark identity or completion mismatch')
        for case, row in zip(cases, data['loads']):
            if row['load_id'] != case['id'] or len(row['runs']) != 5 or any(not r['exact_match'] or r['same'] != r['total'] for r in row['runs']):
                raise ValueError('Measured token mismatch')
            times[case['id']][name[-1]] = [r['time_s'] for r in row['runs']]
    rows = [{'load': k, 'A_mean_s': statistics.mean(v['A']), 'C_mean_s': statistics.mean(v['C']),
             'reduction_pct': 100*(1-statistics.mean(v['C'])/statistics.mean(v['A']))} for k,v in times.items()]
    positive = max(r['reduction_pct'] for r in rows) >= 2 and min(r['reduction_pct'] for r in rows) > -1
    decision = 'GO_FOR_ABBA' if positive else 'NO_GAIN'
    if read(out/'report.json')['decision'] != decision:
        raise ValueError('Saved decision disagrees with offline calculation')
    return {'decision': decision, 'loads': rows, 'identity': identity,
            'token_graph_lifecycle': 'PASS', 'official_score': 'not measured'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(review(args.out), indent=2))
