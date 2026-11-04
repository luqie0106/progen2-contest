"""CPU-only tests of actual tile dispatch and request transitions."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]


class Integration:
    def __init__(self):
        self._key = None
        self._graph = 'graph'
        self._fc_request_tokens = 0
        self._position = 'position'
    def generate(self, prefixes, count):
        self._fc_request_tokens = int(count)
        return 'base-generate'
    def fused_attention(self, *args): return 'base128'
    def _long_attention(self, *args): return 'long128'
    def _allocate(self, batch, capacity):
        if self._key != (batch, capacity):
            self._key = (batch, capacity)
            self._graph = None
        self._attention_fn = self.fused_attention if capacity == 288 else self._long_attention


def load():
    names = ('fc_out_integration.solution', 'long_kv_attention.kernel')
    saved = {n: sys.modules.get(n) for n in names}
    calls = []
    def attention(q, k, v, position, *, scale, tile):
        calls.append((position, scale, tile))
        return 'output', 'compiled'
    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=Integration)
        sys.modules[names[1]] = types.SimpleNamespace(attention=attention)
        spec = importlib.util.spec_from_file_location('tile_test', ROOT / 'load23_attention_tile64/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, calls
    finally:
        for name, value in saved.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def main():
    module, calls = load()
    for cls, expected_tile in ((module.TileProbe, 128), (module.Tile64, 64)):
        model = cls()
        for batch, capacity, count in ((8, 288, 256), (4, 544, 512)):
            model._fc_request_tokens = count
            model._allocate(batch, capacity)
            assert model._tile_active and model._graph is None
            assert model._attention_fn('q', 'k', 'v', 'visible', 0.25) == 'output'
            assert calls[-1] == ('position', 0.25, expected_tile)
            assert model._tile_compiled == 'compiled'
            model._graph = 'same-request-graph'
            model._allocate(batch, capacity)
            assert model._tile_active and model._graph == 'same-request-graph'
            model._fc_request_tokens = count - 1
            model._allocate(batch, capacity)
            assert not model._tile_active and model._graph is None
        model._fc_request_tokens = 512
        model._allocate(4, 544)
        model._graph = 'overlap-graph'
        assert model.generate(['x'] * 4, 64) == 'base-generate'
        assert not model._tile_active and model._graph is None
        assert model._attention_fn.__func__ is Integration._long_attention
    print('Tile64/128 request routes and same-capacity switching: PASS')


if __name__ == '__main__':
    main()
