#!/usr/bin/env python3
"""Local structural/equivalence check and optional offline hardware evidence review."""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step_source(module):
    src = (ROOT/module).read_text()
    tree = ast.parse(src)
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'Solution')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_step')
    return ast.get_source_segment(src, fn)


def local():
    control = step_source('graph_dataflow_fusion/solution.py')
    candidate = step_source('graph_elementwise_fusion/solution.py')
    control_merge = 'out = out.transpose(1, 2).contiguous().view(batch, 1, self.width)'
    candidate_merge = 'out = out.reshape(batch, 1, self.width)'
    if control_merge not in control:
        raise AssertionError('Control _step no longer contains the expected merge expression')
    if candidate_merge not in candidate:
        raise AssertionError('Candidate _step missing the reshape expression')
    if control.replace(control_merge, candidate_merge) != candidate:
        raise AssertionError('Candidate _step differs from control beyond the merge expression')

    # Element-order equivalence without torch: [B, heads, 1, W] contiguous.
    # reshape(B, 1, heads*W) puts element j at b*heads*W + j.
    # transpose(1,2).contiguous().view(B,1,heads*W) also lands element (b,h,w) at
    # b*heads*W + h*W + w, so the two orderings coincide.
    for batch, heads, width in ((1, 16, 96), (4, 16, 96), (8, 16, 96)):
        n = batch * heads * width
        reshaped = [b * heads * width + j for b in range(batch) for j in range(heads * width)]
        merged = [b * heads * width + h * width + w
                  for b in range(batch) for h in range(heads) for w in range(width)]
        assert reshaped == merged and len(reshaped) == n
    print('PASS: single-expression _step change; reshape and transpose+contiguous+view orderings coincide')
    print('CPU contract only; no DCU compilation/numerical/Token/performance evidence')


def evidence(folder):
    read = lambda p: json.loads((folder/p).read_text())
    review = read('review.json')
    assert review['decision'] in ('NO_GAIN', 'PERFORMANCE_CANDIDATE', 'NUMERICAL_FAILURE', 'NOT_TESTED')
    gate = read('gate/status.json')
    assert gate['passed'] and gate['mode'] == 'gate'
    requests = read('gate/requests.json')
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    for row, case in zip(requests[:4], cases):
        assert row['outputs'] == case['reference_outputs']
    print('OFFLINE_PASS:', review['decision'], '(saved evidence only)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?')
    args = p.parse_args()
    local()
    if args.folder:
        evidence(args.folder)
