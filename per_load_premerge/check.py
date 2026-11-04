"""CPU route checks; not a DCU correctness or performance acceptance."""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from positive_load_candidates.check import load, bound


module = load()
# Execute the actual entry with only its imported parent replaced by the CPU fake.
tree = ast.parse((ROOT / 'per_load_premerge/solution.py').read_text())
tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
scope = dict(SelectiveSolution=module.SelectiveSolution)
exec(compile(tree, 'per_load_premerge/solution.py', 'exec'), scope)
model = scope['Solution']()
for batch, capacity, count, active in (
        (8, 288, 256, True), (8, 288, 255, False), (8, 288, 256, True),
        (4, 544, 512, True), (4, 544, 32, False), (4, 544, 512, True),
        (1, 288, 256, False), (8, 288, 256, True)):
    model._fc_request_tokens = count
    before = tuple(p['fc_out'] for p in model._joined_parts)
    model._graph = 'old-graph'
    model._allocate(batch, capacity)
    wanted = model._split8_fc_out if active else model._original_fc_out
    assert bound(model, wanted)
    if any(a is not b for a, b in zip(before, wanted)):
        assert model._graph is None
model.generate(['x'] * 4, 64)
assert not model._fc_out_enabled and bound(model, model._original_fc_out)
for path in (ROOT / 'per_load_premerge').glob('*.py'):
    ast.parse(path.read_text())
print('Per-load entry, same-capacity switches, retained Load1/4 bindings: PASS (CPU only)')
