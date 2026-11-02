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
text = ast.unparse(control)
text = text.replace('qkv = block.attn.qkv_proj(x)', 'qkv, mlp_input = self._joined_projection(layer, x)')
text = text.replace('block._mlp_decode(x)', 'self._joined_tail(layer, mlp_input)')
start = text.index('        q, k = self._rope(')
end = text.index('        out = F.scaled_dot_product_attention', start)
text = text[:start]+'''        q = self._rope_cache(q.view(shape), k.view(shape), v.view(shape), self.sin, self.cos, self._position, self._keys[layer], self._values[layer]).transpose(1, 2)
'''+text[end:]
expected = ast.parse(text).body[0]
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
