"""CPU-only route checks for W16A32 Load2/3 binding; no DCU kernel execution."""
import ast
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeTensor:
    def to(self, dtype):
        return self

    def contiguous(self):
        return self


def load():
    names = ('fc_out_integration.solution', 'load23_scoped.config', 'w16a32.kernel')
    saved = {name: sys.modules.get(name) for name in names}

    class Base:
        def __init__(self):
            # Mirrors Integration preparing its B1 verifier before subclass attributes exist.
            self._allocate(1, 288)
            self.blocks = [types.SimpleNamespace(mlp=types.SimpleNamespace(
                fc_out=types.SimpleNamespace(weight=FakeTensor(), bias=object()))) for _ in range(3)]
            self._joined_weights = [FakeTensor() for _ in self.blocks]
            self._joined_biases = [object() for _ in self.blocks]
            self._fc_out_enabled = False
            self._fc_request_tokens = 0
            self._graph = 'graph'

        def _fp32(self, layer, x):
            return 'fp32'

        def _allocate(self, batch, capacity):
            # Mirrors Scoped resetting projection and fc_out toggle dropping the Graph.
            self._joined_projection = self._fp32
            if not hasattr(self, '_fc_out_enabled'):
                return
            active = (batch, capacity - self._fc_request_tokens, self._fc_request_tokens) in ((8, 32, 256), (4, 32, 512))
            if active != self._fc_out_enabled:
                self._fc_out_enabled = active
                self._graph = None

        def generate(self, prefixes, count):
            self._fc_request_tokens = count
            if (len(prefixes), count) not in ((8, 256), (4, 512)):
                if self._fc_out_enabled:
                    self._fc_out_enabled = False
                    self._graph = None
            return 'generated'

    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=Base)
        sys.modules[names[1]] = types.SimpleNamespace(JOINED_SHAPES=frozenset(((8, 288), (4, 544))))
        sys.modules[names[2]] = types.SimpleNamespace(joined=lambda *a: (('q', 'y'), None),
                                                      fc_out=lambda *a: ('y', None))
        spec = importlib.util.spec_from_file_location('w16a32_test_solution', ROOT / 'w16a32/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Solution, module.HalfFCOut
    finally:
        for name, value in saved.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def kernel_coverage():
    tree = ast.parse((ROOT / 'w16a32/kernel.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_fc_partial')
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For))
    blocks = ast.literal_eval(loop.iter.args[0])
    assign = next(n for n in ast.walk(loop) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'k' for t in n.targets))
    expression = compile(ast.Expression(assign.value), '<partition>', 'eval')
    indices = [eval(expression, {'__builtins__': {}}, dict(split=s, block=b, kk=k))
               for s in range(4) for b in range(blocks) for k in range(64)]
    assert sorted(indices) == list(range(6144))
    source = (ROOT / 'w16a32/kernel.py').read_text()
    assert source.count(".to(tl.float32)") == 2 and source.count("input_precision='ieee'") == 2


def main():
    kernel_coverage()
    cls, half = load()

    class InferenceMode:
        def __enter__(self): pass
        def __exit__(self, *args): pass

    saved = sys.modules.get('torch')
    sys.modules['torch'] = types.SimpleNamespace(float16='fp16', inference_mode=InferenceMode)
    try:
        model = cls()
    finally:
        if saved is None: sys.modules.pop('torch')
        else: sys.modules['torch'] = saved
    assert all(isinstance(fn, half) for fn in model._fixed_fc_out)
    for batch, capacity, count in ((8, 288, 256), (4, 544, 512)):
        model._fc_request_tokens = count
        model._graph = 'old'
        model._allocate(batch, capacity)
        assert model._fc_out_enabled and model._joined_projection == model._half_projection
        # Same capacity, different request: FP32 restored and Graph dropped.
        model._fc_request_tokens = count - 1
        model._allocate(batch, capacity)
        assert not model._fc_out_enabled and model._graph is None
        assert model._joined_projection == model._fp32
    model._fc_request_tokens = 512
    model._allocate(4, 544)
    model._graph = 'old'
    assert model.generate(['x'] * 4, 64) == 'generated'
    assert model._joined_projection == model._fp32 and model._graph is None
    print('W16A32 fc_out K coverage, FP32 widening and Load2/3-only routing: PASS')


if __name__ == '__main__':
    main()
