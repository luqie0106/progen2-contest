"""CPU-only route and same-capacity transition checks."""
import importlib.util
from pathlib import Path
import sys
import types


class Integration:
    def __init__(self):
        self._graph = object()
        self._fc_request_tokens = 0

    def generate(self, prefixes, count):
        self._fc_request_tokens = int(count)
        return 'base-generate'

    def _allocate(self, batch, capacity):
        self._joined_projection = Joined._joined_projection.__get__(self, type(self))


class Joined:
    def _joined_projection(self, layer, x):
        return 'original'


def load():
    saved = {name: sys.modules.get(name) for name in
             ('fc_out_integration.solution', 'load3_joined_n32.kernel', 'load23_joined.solution')}
    for name, module in [
        ('fc_out_integration.solution', types.SimpleNamespace(Solution=Integration)),
        ('load3_joined_n32.kernel', types.SimpleNamespace(project=lambda *args: ('n32',))),
        ('load23_joined.solution', types.SimpleNamespace(Solution=Joined)),
    ]:
        sys.modules[name] = module
    try:
        spec = importlib.util.spec_from_file_location('n32_test_solution', Path(__file__).with_name('solution.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Solution
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def main():
    cls = load()
    model = cls()
    model._fc_request_tokens = 512
    model._allocate(4, 544)
    assert model._n32_active and model._graph is None
    assert model._joined_projection.__func__ is cls._n32_projection
    model._graph = 'captured-n32'
    model._allocate(4, 544)
    assert model._n32_active and model._graph == 'captured-n32'
    assert model._joined_projection.__func__ is cls._n32_projection
    model._fc_request_tokens = 32
    model._allocate(4, 544)
    assert not model._n32_active and model._graph is None
    assert model._joined_projection.__func__ is Joined._joined_projection
    model._fc_request_tokens = 512
    model._allocate(4, 544)
    model._graph = 'captured-n32'
    assert model.generate(['x'] * 4, 64) == 'base-generate'
    assert not model._n32_active and model._graph is None
    assert model._joined_projection.__func__ is Joined._joined_projection
    model._fc_request_tokens = 256
    model._allocate(8, 288)
    assert not model._n32_active and model._joined_projection.__func__ is Joined._joined_projection
    print('Load3 N32 route and transitions: PASS')


if __name__ == '__main__':
    main()
