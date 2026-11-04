"""CPU-only tests of overlap dispatch and Graph invalidation."""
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

    def _fused_step(self):
        return 'serial'

    def _allocate(self, batch, capacity):
        self._step = self._fused_step


def load():
    name = 'fc_out_integration.solution'
    saved = sys.modules.get(name)
    sys.modules[name] = types.SimpleNamespace(Solution=Integration)
    try:
        spec = importlib.util.spec_from_file_location('overlap_test_solution', Path(__file__).with_name('solution.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Solution
    finally:
        if saved is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


def main():
    cls = load()
    model = cls.__new__(cls)
    Integration.__init__(model)
    model._overlap_stream = object()
    model._overlap_active = False
    for batch, capacity, count in ((8, 288, 256), (4, 544, 512)):
        model._fc_request_tokens = count
        model._allocate(batch, capacity)
        assert model._overlap_active and model._graph is None
        assert model._step.__func__ is cls._overlap_step
        model._graph = 'captured-overlap'
        model._allocate(batch, capacity)
        assert model._overlap_active and model._graph == 'captured-overlap'
        model._fc_request_tokens = count - 1
        model._allocate(batch, capacity)
        assert not model._overlap_active and model._graph is None
        assert model._step.__func__ is Integration._fused_step
    model._fc_request_tokens = 512
    model._allocate(4, 544)
    model._graph = 'captured-overlap'
    assert model.generate(['x'] * 4, 64) == 'base-generate'
    assert not model._overlap_active and model._graph is None
    assert model._step.__func__ is Integration._fused_step
    check_stream_order(cls)
    print('Overlap request routes, transitions and stream order: PASS')


def check_stream_order(cls):
    trace = []
    current = ['main']

    class Stream:
        def __init__(self, name): self.name = name
        def wait_stream(self, other): trace.append((self.name, 'wait', other.name))

    main_stream, branch = Stream('main'), Stream('branch')

    class Tensor:
        def __init__(self, label): self.label = label
        def view(self, *args): return self
        def transpose(self, *args): return self
        def contiguous(self): return self
        def split(self, *args, **kwargs): return (Tensor('q'), Tensor('v'), Tensor('k'))
        def record_stream(self, stream): trace.append((self.label, 'record', stream.name))
        def index_fill_(self, *args): return self
        def index_select(self, *args): return self
        def index_copy_(self, *args): return self
        def argmax(self, *args, **kwargs): return self
        def copy_(self, *args): return self
        def add_(self, *args): return self
        def __getitem__(self, key): return self
        def __add__(self, other): return Tensor('sum')

    class Context:
        def __enter__(self): current[0] = 'branch'
        def __exit__(self, *args): current[0] = 'main'

    cuda = types.SimpleNamespace(current_stream=lambda device: main_stream,
                                 stream=lambda stream: Context())
    fake_torch = types.SimpleNamespace(cuda=cuda)
    saved = sys.modules.get('torch')
    sys.modules['torch'] = fake_torch
    try:
        model = cls.__new__(cls)
        model.device = 'device'
        model._key = (4, 544)
        model._position = Tensor('position')
        model._visible = Tensor('visible')
        model._input = Tensor('input')
        model._tokens = Tensor('tokens')
        model._counter = Tensor('counter')
        model.allowed_ids = Tensor('allowed')
        model._overlap_stream = branch
        model.heads, model.head_width, model.width = 1, 1, 1
        model.sin = model.cos = Tensor('table')
        model.scales = [1, 1]
        model._keys = [Tensor('k0'), Tensor('k1')]
        model._values = [Tensor('v0'), Tensor('v1')]
        ln = types.SimpleNamespace(weight=Tensor('w'), bias=Tensor('b'), eps=1e-5)
        attention_block = types.SimpleNamespace(out_proj=lambda x: x, resid_dropout=lambda x: x)
        model.blocks = [types.SimpleNamespace(ln_1=lambda x: Tensor('norm'), attn=attention_block),
                        types.SimpleNamespace(ln_1=ln, attn=attention_block)]
        transformer = types.SimpleNamespace(wte=lambda x: Tensor('embed'), drop=lambda x: x,
                                            ln_f=lambda x: x)
        model.model = types.SimpleNamespace(transformer=transformer, lm_head=lambda x: Tensor('logits'))
        model._joined_projection = lambda layer, x: (trace.append(('main', 'joined', layer)) or Tensor('qkv'), Tensor('mlp_input'))
        def mlp(layer, x):
            assert current[0] == 'branch'
            trace.append(('branch', 'mlp', layer))
            return Tensor('mlp_out')
        model._joined_tail = mlp
        model._rope_cache = lambda *args: Tensor('q')
        def attention(*args):
            assert current[0] == 'main'
            trace.append(('main', 'attention'))
            return Tensor('attention')
        model._attention_fn = attention
        def tail(*args):
            trace.append(('main', 'tail'))
            return Tensor('h'), Tensor('x')
        model._compiled_tail = tail
        model._overlap_step()
        for layer in range(2):
            start = trace.index(('main', 'joined', layer))
            fork = trace.index(('branch', 'wait', 'main'), start)
            mlp_at = trace.index(('branch', 'mlp', layer), fork)
            attention_at = trace.index(('main', 'attention'), mlp_at)
            join = trace.index(('main', 'wait', 'branch'), attention_at)
            assert start < fork < mlp_at < attention_at < join
            if layer == 0:
                assert join < trace.index(('main', 'tail'), join) < trace.index(('main', 'joined', 1))
    finally:
        if saved is None: sys.modules.pop('torch', None)
        else: sys.modules['torch'] = saved


if __name__ == '__main__':
    main()
