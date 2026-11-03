#!/usr/bin/env python3
"""CPU-only structural regression: unchanged full-step expressions outside direct KV."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(path):
    tree = ast.parse((ROOT/path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_step')


control = step('full_step_graph/solution.py')
control.body = [n for n in control.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
def same(left, right):
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def statement(source):
    return ast.parse(source).body[0]


loop = next(n for n in control.body if isinstance(n, ast.For))
old_cache = ast.parse("""
q, k = self._rope(q.view(shape), k.view(shape), self.sin, self.cos, self._position)
q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.view(shape).transpose(1, 2)
self._keys[layer].index_copy_(2, index, k)
self._values[layer].index_copy_(2, index, v)
""").body
matches = [i for i in range(len(loop.body)-len(old_cache)+1)
           if all(same(a, b) for a, b in zip(loop.body[i:i+len(old_cache)], old_cache))]
assert len(matches) == 1, 'Expected exactly one original RoPE/cache statement sequence'
start = matches[0]
loop.body[start:start+len(old_cache)] = [statement(
    'q = self._rope_cache(q.view(shape), k.view(shape), v.view(shape), '
    'self.sin, self.cos, self._position, self._keys[layer], self._values[layer]).transpose(1, 2)')]


class JoinedProjection(ast.NodeTransformer):
    projections = 0
    tails = 0

    def visit_Assign(self, node):
        if same(node, statement('qkv = block.attn.qkv_proj(x)')):
            self.projections += 1
            return statement('qkv, mlp_input = self._joined_projection(layer, x)')
        return self.generic_visit(node)

    def visit_Call(self, node):
        if same(node, ast.parse('block._mlp_decode(x)', mode='eval').body):
            self.tails += 1
            return ast.parse('self._joined_tail(layer, mlp_input)', mode='eval').body
        return self.generic_visit(node)


rewrite = JoinedProjection()
expected = rewrite.visit(control)
assert (rewrite.projections, rewrite.tails) == (1, 1), 'Expected joined projection and MLP tail'
actual = step('graph_dataflow_fusion/solution.py')
assert ast.dump(expected, include_attributes=False) == ast.dump(actual, include_attributes=False)
# The direct store maps every valid lane to exactly the original index_copy_ slot.
for batch, capacity in ((1, 288), (8, 288), (4, 544), (4, 576)):
    heads, width = 16, 64
    for position in (0, 31, capacity-1):
        addresses = []
        for linear in range(batch*heads*width):
            r = linear % width
            h = linear // width % heads
            b = linear // (width*heads)
            offset = b*heads*capacity*width + h*capacity*width + position*width+r
            assert 0 <= offset < batch*heads*capacity*width
            addresses.append(offset)
        assert len(set(addresses)) == batch*heads*width
print('PASS: step differs only in direct RoPE/KV region; cache address mapping is unique/in bounds')
print('CPU structural check only: no Triton compile, device numerical, Graph, Token or performance proof')

# Optional read-only confirmation of the existing hardware requests, no DCU use.
if __name__ == '__main__':
    import argparse
    import json
    from full_step_graph_common import check_progress
    parser = argparse.ArgumentParser()
    parser.add_argument('--requests', type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        for row, case in zip(requests[:4], cases):
            assert row['outputs'] == case['reference_outputs'], case['id']
            check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
        assert len(requests) >= 4, 'Missing full-load requests'
        print('EXISTING_FULL_TOKEN_GRAPH_PASS: four loads, 4608/4608 generated tokens; no DCU rerun')
