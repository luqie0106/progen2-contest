#!/usr/bin/env python3
"""Local structural checks, or offline verification of this exact run directory."""
import argparse
import ast
import hashlib
import json
import sys
import types
from pathlib import Path

from mlp_native_common import ROOT, sha
from mlp_routing_stats import summarize

sys.path.insert(0, str(ROOT))


def local():
    from mlp_routing_overhead import SharedPlans
    from mlp_native_decode_only.core import ROUTES
    from mlp_routing_variants import install
    cfg = json.loads((ROOT/'tools/mlp_routing_config.json').read_text())
    assert cfg['routes'] == {r:{str(m):v for m,v in routes.items()} for r,routes in ROUTES.items()}
    created = []
    def create(w, b, routes):
        plan = object(); created.append(plan); return plan
    cache = SharedPlans(types.SimpleNamespace(LinearPlan=create))
    weight, bias = object(), object()
    first = cache.LinearPlan(weight,bias,{1:9751})
    assert cache.LinearPlan(weight,bias,{1:9751}) is first
    assert len(created) == 1 and cache.requests == 2
    assert cache.LinearPlan(object(),bias,{1:9751}) is not first
    assert cache.LinearPlan(weight,bias,{1:9639}) is not first
    for name in ('mlp_native/native.cpp','mlp_native_decode_only/core.py'):
        import subprocess
        original = subprocess.check_output(['git','show',cfg['base']+':'+name],cwd=ROOT)
        assert hashlib.sha256(original).hexdigest() == sha(ROOT/name)
    rows = [dict(block=b,mode=m,wall_us=100+(0 if m=='A' else 5))
            for b in range(12) for m in cfg['modes'] for _ in range(2)]
    stats = summarize(rows,cfg['modes'],100)
    assert stats['comparisons']['A->B']['mean_saving_us'] == -5
    assert stats['comparisons']['A->B']['ci95_relative_percent'][1] < 0
    try:
        summarize(rows[:-1],cfg['modes'],100)
    except ValueError:
        pass
    else:
        raise AssertionError('Incomplete block accepted')
    # Execute each generated installer on an empty holder with a fake import.
    # This tests source transformations/compilation only, not tensor correctness.
    previous = sys.modules.get('torch')
    sys.modules['torch'] = types.SimpleNamespace(nn=types.SimpleNamespace(Module=object))
    try:
        native = types.SimpleNamespace(_routing_sources={})
        holder = types.SimpleNamespace(transformer=types.SimpleNamespace(h=[]))
        for mode in cfg['modes']:
            if mode in ('A','C'): continue
            try: install(holder,native,mode)
            except ValueError as exc: assert str(exc) == 'Expected 27 actual ProGen blocks'
            tree = ast.parse(native._routing_sources[mode])
            assert isinstance(tree,ast.Module)
        b = native._routing_sources['B']
        assert 'return self.original(x)' in b
        assert 'counts[' in b and 'use_native = route(' in b
        assert 'counts[' not in native._routing_sources['B_no_counts']
        assert 'use_native = route(' not in native._routing_sources['C_inline']
        assert 'self.self' not in native._routing_sources['C_inline']
        assert 'self.plan.run(x, ROUTES[self.role][m])' in native._routing_sources['C_run']
    finally:
        if previous is None: del sys.modules['torch']
        else: sys.modules['torch'] = previous
    print('PASS: local structure/statistics only; no Torch/HIP validation')


def offline(out):
    manifest = json.loads((out/'evidence-sha256.json').read_text())
    for name,digest in manifest.items():
        assert sha(out/name) == digest, name
    status = json.loads((out/'status.json').read_text())
    assert status['status'] == 'COMPLETED' and status['hardware'] == 'MEASURED'
    cfg = json.loads((out/'config.json').read_text())
    plans = json.loads((out/'plan-installation.json').read_text())
    assert plans['unique_plans'] == 54
    assert plans['requests'] == 54*(len(cfg['modes'])-1)
    identity = json.loads((out/'identity.json').read_text())
    assert sha(out/'config.json') == identity['config_sha256']
    numerical = json.loads((out/'numerical.json').read_text())
    assert len(numerical) == 24*len(cfg['targets'])*len(cfg['modes'])
    assert all(r['passed'] and r['finite'] and r['rtol']==1e-4 and r['atol']==1e-5 for r in numerical)
    routes = json.loads((out/'routes.json').read_text())
    assert len(routes) == 24*len(cfg['modes'])
    assert len({(r['capture'],r['mode']) for r in routes}) == len(routes)
    for row in routes:
        phase = row['capture'].rsplit(':',1)[1]
        expected = 'native' if row['mode'].startswith('C') and phase == 'decode' else 'aten'
        assert len(row['paths']) == 2 and {p['role'] for p in row['paths']} == {'fc_in','fc_out'}
        assert all(p['path'] == expected for p in row['paths'])
        if expected == 'native':
            assert all(p['solution'] in cfg['routes'][p['role']].values() for p in row['paths'])
    rows = [json.loads(line) for line in (out/'raw.jsonl').read_text().splitlines()]
    summary = json.loads((out/'summary.json').read_text())
    assert len(summary) == 24*len(cfg['targets'])*len(cfg['scopes'])
    assert len(rows) == len(summary)*cfg['blocks']*len(cfg['modes'])*2
    keys = {(r['capture'],r['target'],r['scope']) for r in summary}
    assert len(keys) == len(summary)
    for entry in summary:
        group = [r for r in rows if (r['capture'],r['target'],r['scope']) ==
                 (entry['capture'],entry['target'],entry['scope'])]
        assert len(group) == cfg['blocks']*len(cfg['modes'])*2
        for block in range(cfg['blocks']):
            legs = [r for r in group if r['block']==block]
            order = [r['mode'] for r in legs]
            assert order == order[::-1] and set(order) == set(cfg['modes'])
        assert entry['statistics'] == summarize(group,cfg['modes'],cfg['bootstrap'],cfg['seed'])
    print('PASS: saved hashes, coverage, paired statistics; not full-model acceptance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',nargs='?',type=Path)
    args = parser.parse_args()
    offline(args.out) if args.out else local()
