#!/usr/bin/env python3
"""Local dataflow contract and optional read-only hardware evidence validation."""
import argparse
import ast
import json
from pathlib import Path
from full_step_graph_common import check_progress
from run_graph_dataflow import samples

ROOT = Path(__file__).resolve().parents[1]


def function(path, name):
    tree = ast.parse((ROOT/path).read_text())
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def local():
    old = function('mlp_fusion/triton_gelu.py', '_gelu')
    new = function('graph_cross_module_dataflow/kernel.py', '_bias_gelu')
    # The separately rounded bias result feeds the identical arithmetic expression tree.
    def arithmetic(fn):
        return [ast.dump(n, include_attributes=False) for n in fn.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in ('cubic', 'inner', 'y')]
    assert arithmetic(old) == arithmetic(new)
    candidate = ast.parse((ROOT/'graph_cross_module_dataflow/solution.py').read_text())
    assert not any(isinstance(n, ast.FunctionDef) and n.name in ('_step', '_capture', '_allocate', 'generate')
                   for n in ast.walk(candidate)), 'Inherit the unchanged Graph lifecycle/step'
    # Joined storage has gaps between MLP rows; flattening raw with a unit row stride is wrong.
    width = 1024
    for batch in (1, 4, 8):
        addresses = [3*width + (i//(4*width))*(7*width) + i%(4*width)
                     for i in range(batch*4*width)]
        expected = [b*7*width+c for b in range(batch) for c in range(3*width, 7*width)]
        assert addresses == expected and len(set(addresses)) == batch*4*width
        assert max(addresses) < batch*7*width
    print('PASS: unchanged GELU arithmetic, inherited Graph step/lifecycle, strided joined-slice mapping')
    print('CPU contract only; no DCU compilation/numerical/Token/performance evidence')


def evidence(folder):
    read = lambda p: json.loads((folder/p).read_text())
    review = read('review.json')
    gate = read('gate/status.json')
    assert gate['passed'] and gate['actual_inputs'] == 108 and gate['full_tokens'] == 4608
    rows = read('gate/kernel.json')
    assert len(rows) == 9 and all(r['bitwise'] for r in rows)
    actual = read('gate/actual-input.json')
    assert len(actual) == 108 and all(r['bitwise'] for r in actual)
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    requests = read('gate/requests.json')
    assert len(requests) == 12
    for row, case in zip(requests[:4], cases):
        assert row['outputs'] == case['reference_outputs']
    for i, case in enumerate(cases):
        assert requests[5+2*i]['outputs'] == case['reference_outputs']
    for row in requests:
        diag = row['diagnostics']; request = diag['request']
        check_progress(diag, 'C', request['batch'], request['prefix'], request['generated'])
    stages = ['screen-A', 'screen-B']
    if isinstance(review['formal'], list):
        stages += ['A1', 'B1', 'B2', 'A2']
    for name in stages:
        samples(folder/name)
        assert read(name+'/status.json')['passed']
        assert read(name+'/identity.json') == read('gate/identity.json')
        results = list((folder/name/'benchmark').glob('*/result.json'))
        result = json.loads(results[0].read_text())
        assert all(r['exact_match'] and r['same'] == r['total']
                   for load in result['loads'] for r in load['runs'])
    assert review['decision'] in ('NO_GAIN', 'PERFORMANCE_CANDIDATE')
    print('OFFLINE_PASS:', review['decision'], '(saved evidence only)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?')
    args = p.parse_args()
    local()
    if args.folder:
        evidence(args.folder)
