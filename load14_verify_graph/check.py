"""CPU-only routing and padding checks for the Load1/4 verifier Graph; no DCU."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Buffer:
    """Minimal list-backed stand-in for the fixed device buffers."""
    def __init__(self, rows, width, fill=0):
        self.data = [[fill] * width for _ in range(rows)]
        self.shape = (rows, width)

    def zero_(self):
        for row in self.data:
            row[:] = [0] * len(row)

    def __getitem__(self, key):
        rows, cols = key
        return View(self, cols)


class View:
    def __init__(self, base, cols):
        self.base, self.cols = base, cols

    def copy_(self, other):
        for row, values in zip(self.base.data, other):
            row[self.cols] = values


def load():
    names = ('fc_out_integration.solution', 'multi_token_verification.lookup')
    saved = {name: sys.modules.get(name) for name in names}

    class Base:
        calls = []

        def __init__(self, *a, **kw):
            self.candidate_k = 16
            self._capture_count = 0

        def _verify_rows(self, inputs, positions, sizes, single_native=False):
            Base.calls.append(('eager', single_native))
            return 'eager'

        def _bind_fc(self, active):
            Base.calls.append(('bind', active))

        def _check_prefixes(self, prefixes):
            return list(prefixes)

        def generate(self, prefixes, count):
            return 'integration'

    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=Base)
        sys.modules[names[1]] = types.SimpleNamespace(plan_rows=None, commit_rows=None)
        spec = importlib.util.spec_from_file_location('verify_graph_test', ROOT / 'load14_verify_graph/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, Base
    finally:
        for name, value in saved.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def main():
    module, base = load()
    cls = module.Solution
    assert module.ROUTES == {(1, 256): 288} and module.WIDTH == 17
    prepared = []
    cls._prepare_verify_graph = lambda self, b, c: prepared.append((b, c))
    model = cls()
    assert prepared == [(1, 288)] and model._eager_rows is False

    # Replay copies padded inputs, positions and sizes; returns only real width.
    state = module._State()
    state.inputs = Buffer(4, 17, fill=9)
    state.positions = types.SimpleNamespace(copy_=lambda v: setattr(state, 'pos', v))
    state.sizes = types.SimpleNamespace(copy_=lambda v: setattr(state, 'size', v))
    replays = []
    state.graph = types.SimpleNamespace(replay=lambda: replays.append(1))

    class Output:
        def __getitem__(self, key):
            return ('output', key[1].stop)
    state.output = Output()
    model._verify_graphs = {(4, 576): state}
    model._row_key = (4, 576)
    inputs = types.SimpleNamespace(shape=(4, 3))
    rows = [[1, 2, 3]] * 4
    model._verify_replays = 0
    model._last_route = 'verify-graph'
    result = cls._verify_rows(model, type('T', (), dict(shape=(4, 3), __iter__=lambda s: iter(rows)))(),
                              [5, 6, 7, 8], [3, 3, 3, 3])
    assert result == ('output', 3) and replays == [1] and model._verify_replays == 1
    assert all(row == [1, 2, 3] + [0] * 14 for row in state.inputs.data)
    assert state.pos == [5, 6, 7, 8] and state.size == [3, 3, 3, 3]
    for bad in ((3, 3), (4, 18)):
        try:
            cls._verify_rows(model, types.SimpleNamespace(shape=bad), None, None)
            raise AssertionError('Expected shape rejection')
        except ValueError:
            pass
    # Single-native and warmup paths stay eager.
    base.calls.clear()
    assert cls._verify_rows(model, inputs, None, None, single_native=True) == 'eager'
    model._eager_rows = True
    assert cls._verify_rows(model, inputs, None, None) == 'eager'
    model._eager_rows = False
    # Load4 multi-token keeps the integration eager verifier.
    model._last_route = 'multi-k16'
    assert cls._verify_rows(model, inputs, None, None) == 'eager'

    # Route selection: only exact Load1/4 shapes use the verifier Graph.
    model._generate_rows = lambda p, c, cap: ('rows', len(p), c, cap)
    base.calls.clear()
    assert model.generate(['x'], 256) == ('rows', 1, 256, 288) and model._last_route == 'verify-graph'
    assert model._fc_request_tokens == 256 and base.calls == [('bind', False)]
    for batch, count in ((8, 256), (4, 512), (4, 64), (1, 255), (4, 63), (2, 64)):
        assert model.generate(['x'] * batch, count) == 'integration' and model._last_route == 'single-graph'
    print('Load1/4 verifier Graph routing, padding and shape rejection: PASS')


if __name__ == '__main__':
    main()
