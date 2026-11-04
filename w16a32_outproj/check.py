"""CPU-only checks: out_proj swap is scoped to Load2/3 Graph capture and restored."""
import ast
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load():
    names = ('w16a32_load1_graph.solution', 'w16a32.kernel')
    saved = {n: sys.modules.get(n) for n in names}

    class Base:
        seen = []

        def __init__(self, *a, **kw):
            self.blocks = [types.SimpleNamespace(attn=types.SimpleNamespace(out_proj='linear%d' % i))
                           for i in range(3)]
            self._fc_out_enabled = False

        def _capture(self):
            Base.seen.append([b.attn.out_proj for b in self.blocks])
            if getattr(self, 'fail', False):
                raise RuntimeError('capture failed')

    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=Base)
        sys.modules[names[1]] = types.SimpleNamespace(out_proj=None)
        spec = importlib.util.spec_from_file_location('outproj_test', ROOT / 'w16a32_outproj/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Solution, Base
    finally:
        for n, v in saved.items():
            if v is None: sys.modules.pop(n, None)
            else: sys.modules[n] = v


def main():
    cls, base = load()
    model = cls.__new__(cls)
    base.__init__(model)
    model._half_out = ('h0', 'h1', 'h2')
    original = [b.attn.out_proj for b in model.blocks]
    for enabled, expect in ((True, ['h0', 'h1', 'h2']), (False, original)):
        model._fc_out_enabled = enabled
        cls._capture(model)
        assert base.seen[-1] == expect and model._out_captured == enabled
        assert [b.attn.out_proj for b in model.blocks] == original
    model._fc_out_enabled, model.fail = True, True
    try:
        cls._capture(model)
        raise AssertionError('Expected failure')
    except RuntimeError:
        pass
    assert [b.attn.out_proj for b in model.blocks] == original
    source = (ROOT / 'w16a32/kernel.py').read_text()
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_out_partial')
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For))
    assert ast.literal_eval(loop.iter.args[0]) * 64 * 4 == 1536 and '384' in ast.unparse(fn)
    print('out_proj swap scoped to Load2/3 capture, restored on success and failure; K covered: PASS')


if __name__ == '__main__':
    main()
