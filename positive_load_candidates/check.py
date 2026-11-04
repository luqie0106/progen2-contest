"""CPU-only tests for per-load binding and same-capacity route switches."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fc_out_splitk8_token.check_routes import load as load_existing


def load():
    candidate, fixed8 = load_existing()
    integration = candidate.__mro__[1]
    names = ('fc_out_integration.solution', 'fc_out_splitk8_token.solution')
    saved = {name: sys.modules.get(name) for name in names}
    try:
        sys.modules[names[0]] = types.SimpleNamespace(Solution=integration)
        sys.modules[names[1]] = types.SimpleNamespace(FixedFCOut8=fixed8)
        spec = importlib.util.spec_from_file_location('positive_load_test', ROOT / 'positive_load_candidates/solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in saved.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def bound(model, expected):
    return all(part['fc_out'] is fn for part, fn in zip(model._joined_parts, expected))


def main():
    module = load()
    for cls, selected in ((module.Load2Solution, 2), (module.Load3Solution, 3)):
        model = cls()
        for batch, capacity, count, loadnum in ((8, 288, 256, 2), (4, 544, 512, 3),
                                                 (8, 288, 256, 2), (4, 544, 512, 3)):
            model._graph = 'old-graph'
            model._fc_request_tokens = count
            before = tuple(p['fc_out'] for p in model._joined_parts)
            model._allocate(batch, capacity)
            wanted = model._split8_fc_out if loadnum == selected else model._fixed_fc_out
            assert model._fc_out_enabled and bound(model, wanted)
            if any(a is not b for a, b in zip(before, wanted)):
                assert model._graph is None
        model._graph = 'old-graph'
        model._fc_request_tokens = 32
        model._allocate(4, 544)
        assert not model._fc_out_enabled and model._graph is None
        assert bound(model, model._original_fc_out)
        model._fc_request_tokens = 512
        model._allocate(4, 544)
        model._graph = 'old-graph'
        model.generate(['x'] * 4, 64)
        assert not model._fc_out_enabled and model._graph is None
        assert bound(model, model._original_fc_out)
    print('Selective Load2/Load3 dispatch and same-capacity switches: PASS')


if __name__ == '__main__':
    main()
