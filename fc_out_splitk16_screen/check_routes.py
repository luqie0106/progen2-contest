"""CPU-only partition coverage and real dispatch binding checks."""
import ast
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load():
    names = ('load14_load23_scoped.solution', 'fc_out_full.fc_callable',
             'fc_out_integration.solution', 'fc_out_splitk16_screen.kernel')
    saved = {name: sys.modules.get(name) for name in names}

    class Base:
        def __init__(self):
            fc = lambda: types.SimpleNamespace(weight=object(), bias=object())
            self.blocks = [types.SimpleNamespace(mlp=types.SimpleNamespace(fc_out=fc())) for _ in range(3)]
            self._joined_parts = [dict(fc_out=object()) for _ in self.blocks]
            self._graph = 'graph'
        def _allocate(self, batch, capacity): pass
        def generate(self, prefixes, count): return 'generated'

    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=Base)
        sys.modules[names[1]] = types.SimpleNamespace(FixedFCOut=lambda *args: object())
        spec = importlib.util.spec_from_file_location(names[2], ROOT / 'fc_out_integration/solution.py')
        original = importlib.util.module_from_spec(spec)
        sys.modules[names[2]] = original
        spec.loader.exec_module(original)
        sys.modules[names[3]] = types.SimpleNamespace(project=lambda *args: ('out', ('partial', 'finish')))
        spec = importlib.util.spec_from_file_location('splitk16_test_solution', ROOT / 'fc_out_splitk16_screen/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Solution, module.FixedFCOut16
    finally:
        for name, value in saved.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def main():
    tree = ast.parse((ROOT / 'fc_out_splitk16_screen/kernel.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_partial')
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For))
    blocks = ast.literal_eval(loop.iter.args[0])
    assign = next(n for n in ast.walk(loop) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'k' for t in n.targets))
    expression = compile(ast.Expression(assign.value), '<partition>', 'eval')
    indices = [eval(expression, {'__builtins__': {}}, dict(split=s, block=b, kk=k))
               for s in range(16) for b in range(blocks) for k in range(64)]
    assert sorted(indices) == list(range(6144))
    cls, fixed = load()
    model = cls()
    assert all(isinstance(fn, fixed) for fn in model._fixed_fc_out)
    for batch, capacity, count in ((8, 288, 256), (4, 544, 512)):
        model._fc_request_tokens = count
        model._allocate(batch, capacity)
        assert model._fc_out_enabled
        assert all(p['fc_out'] is fn for p, fn in zip(model._joined_parts, model._fixed_fc_out))
        model._graph = 'old'
        model._fc_request_tokens = count - 1
        model._allocate(batch, capacity)
        assert not model._fc_out_enabled and model._graph is None
        assert all(p['fc_out'] is fn for p, fn in zip(model._joined_parts, model._original_fc_out))
    model._fc_request_tokens = 512
    model._allocate(4, 544)
    model._graph = 'old'
    assert model.generate(['x'] * 4, 64) == 'generated'
    assert not model._fc_out_enabled and model._graph is None
    print('Split-K16 covers K exactly once; request routing and rebinding: PASS')


if __name__ == '__main__':
    main()
