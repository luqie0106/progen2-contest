#!/usr/bin/env python3
"""Read-only evidence and paired-statistics audit; never runs inference."""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict

from mlp_native_common import sha
from mlp_routing_stats import summarize
from run_mlp_block_dispatch import CONFIG, MODES, validate_checkout


def equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys()==b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a, float):
        return isinstance(b, (float,int)) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10)
    return type(a) is type(b) and a==b


def review(root):
    def read(name): return json.loads((root/name).read_text())
    status = read('status.json')
    if status['status']!='COMPLETED' or status['hardware']!='MEASURED':
        raise ValueError('Incomplete hardware experiment')
    if read('config.json')!=CONFIG: raise ValueError('Configuration mismatch')
    identity = read('identity.json')
    validate_checkout(identity)
    if read('identity-after.json') != identity:
        raise ValueError('Branch/HEAD/worktree/source hashes changed during execution')
    for name, digest in read('evidence-sha256.json').items():
        if Path(name).name!=name or sha(root/name)!=digest: raise ValueError('Evidence hash: '+name)
    cases = json.loads((Path(__file__).resolve().parents[1]/'public_test_data/public_cases.json').read_text())['loads']
    expected = {f'{c["id"]}:{layer}:{phase}' for c in cases for layer in CONFIG['layers'] for phase in ('prefill','decode')}
    shape = {f'{c["id"]}:{layer}:{phase}': (phase, c['batch_size']*(c['prefix_tokens'] if phase=='prefill' else 1))
             for c in cases for layer in CONFIG['layers'] for phase in ('prefill','decode')}
    capture = read('capture-outputs.json')
    if len(capture)!=4 or any(not r['equal'] or r['outputs']!=r['reference'] for r in capture):
        raise ValueError('Control short capture mismatch')
    routes = read('routes.json')
    if len(routes)!=72 or {(r['case'],r['mode']) for r in routes}!={(k,m) for k in expected for m in MODES}:
        raise ValueError('Route coverage')
    for row in routes:
        native = shape[row['case']][0]=='decode'
        want = (['prebound_C'] if row['mode']=='C' else ['prebound_B','fc_in','fc_out']) if native and row['mode']!='A' else ['fc_in','fc_out']
        if row['paths']!=want: raise ValueError('Unexpected observed entrance')
    def check(value):
        if isinstance(value, dict):
            if value.get('passed') is not True: raise ValueError('Local numerical failure')
        elif isinstance(value, list):
            for item in value: check(item)
    numerical = read('numerical.json')
    coverage = {(k,s,m) for k in expected for s in CONFIG['scopes'] for m in MODES}
    if len(numerical)!=len(coverage) or {(r['case'],r['scope'],r['mode']) for r in numerical}!=coverage:
        raise ValueError('Numerical coverage')
    for row in numerical: check(row['checks'])
    grouped = defaultdict(list)
    for line in (root/'raw.jsonl').read_text().splitlines():
        row = json.loads(line)
        if (row['phase'],row['M'])!=shape[row['case']]: raise ValueError('Phase/M mismatch')
        grouped[(row['case'],row['scope'])].append(row)
    keys = {(k,s) for k in expected for s in CONFIG['scopes']}
    summaries = read('summary.json')
    if set(grouped)!=keys or len(summaries)!=len(keys) or {(r['case'],r['scope']) for r in summaries}!=keys:
        raise ValueError('Timing scope/case coverage')
    for entry in summaries:
        rows = grouped[(entry['case'],entry['scope'])]
        rng = __import__('random').Random(CONFIG['seed'])
        if len(rows)!=CONFIG['blocks']*6: raise ValueError('Incomplete timing legs')
        for block in range(CONFIG['blocks']):
            order = list(MODES); rng.shuffle(order)
            legs = rows[block*6:(block+1)*6]
            if [r['mode'] for r in legs]!=order+order[::-1] or any(r['block']!=block or r['leg']!=i for i,r in enumerate(legs)):
                raise ValueError('Random/reverse timing order mismatch')
        computed = summarize(rows,MODES,CONFIG['bootstrap'],CONFIG['seed'])
        if not equal(computed,entry['statistics']): raise ValueError('Recomputed statistics differ')
    return dict(audit='PASS', cases=24, scopes=48, numerical_records=144,
                timing_legs=sum(map(len,grouped.values())), full_tokens='NOT_RUN',
                formal_gate2='NOT_RUN', benchmark='NOT_RUN',
                boundary='Local input/block diagnostics, not model acceptance or promotion')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(review(parser.parse_args().directory),indent=2))
