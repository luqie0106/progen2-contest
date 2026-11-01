#!/usr/bin/env python3
"""Execute the transformed upstream block with fake operators, never DCU timings."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_block_dispatch.core import bind_mlp, block_forward, install
from run_mlp_block_dispatch import SERVER_UNTRACKED, validate_checkout

SOURCE = ROOT / 'progen2/models/progen/modeling_progen.py'
TREE = ast.parse(SOURCE.read_text())


def upstream(name):
    cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == name)
    fn = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['forward']


class Tensor:
    dtype = 'torch.float32'
    device = 'cuda:0'
    is_cuda = True
    def __init__(self, shape=(4, 1, 1536), value=1, contiguous=True):
        self.shape, self.value, self.contiguous = shape, value, contiguous
    def dim(self): return len(self.shape)
    def is_contiguous(self): return self.contiguous
    def __add__(self, other): return Tensor(self.shape, self.value + other.value)


class Linear:
    def __init__(self, role, log):
        self.role, self.log = role, log
        self.weight = Tensor((6144, 1536) if role == 'fc_in' else (1536, 6144))
        self.bias = Tensor((self.weight.shape[0],))
    def __call__(self, x):
        self.log.append(self.role)
        return Tensor((*x.shape[:-1], self.weight.shape[0]), x.value + 1)


class MLP:
    forward = upstream('ProGenMLP')
    training = False
    def __init__(self, log):
        self.fc_in, self.fc_out = Linear('fc_in', log), Linear('fc_out', log)
        self.act = lambda x: Tensor(x.shape, x.value * 2)
        self.dropout = lambda x: Tensor(x.shape, x.value + 3)
    def __call__(self, x): return self.forward(x)


class Block:
    forward = upstream('ProGenBlock')
    training = False
    def __init__(self, log):
        self.mlp = MLP(log)
        self.ln_1 = lambda x: x
        self.attn = lambda x, **kw: (Tensor(x.shape, 7), kw['layer_past'], 'attention')
    def __call__(self, *args, **kwargs): return self.forward(*args, **kwargs)


class Native:
    def __init__(self): self.calls = []
    def LinearPlan(self, weight, bias, routes):
        def forward(x):
            self.calls.append((x.shape[0], dict(routes)))
            return Tensor((*x.shape[:-1], weight.shape[0]), x.value + 1)
        return SimpleNamespace(forward=forward)


class Tests(unittest.TestCase):
    def test_checkout_accepts_only_reported_untracked_paths(self):
        identity = dict(branch='feat/mlp-block-dispatch', worktree='')
        validate_checkout(identity)
        identity['worktree'] = '\n'.join('?? '+p for p in sorted(SERVER_UNTRACKED))
        validate_checkout(identity)
        for artifact in ('capture.other.tar.gz','native-api-other.tar.gz',
                         'out-proj-rocblas-headers-20261101T095117Z.tar.gz'):
            validate_checkout(dict(identity,worktree='?? '+artifact))
        for change in (' M mlp_block_dispatch/core.py', 'M  tools/run_mlp_block_dispatch.py',
                       '?? tools/new_probe.py', '?? reports/new-file.md',
                       '?? fixed-mlp-results.tar.gz.extra', '?? checkpoints/new.py',
                       '?? reports/capture.other.tar.gz', '?? archive.tar.gz/',
                       ' M native-api-other.tar.gz',
                       ' M tools/probe_hip_graph.py'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_checkout(dict(identity, worktree=change))
        with self.assertRaises(ValueError):
            validate_checkout(dict(identity, branch='main'))

    def setup_model(self, mode='C'):
        log = []; native = Native(); blocks = [Block(log) for _ in range(27)]
        model = SimpleNamespace(training=False, transformer=SimpleNamespace(h=blocks))
        originals = [(b.mlp, b.mlp.fc_in, b.mlp.fc_out) for b in blocks]
        install(model, native, mode)
        for b, objects in zip(blocks, originals):
            self.assertEqual((b.mlp, b.mlp.fc_in, b.mlp.fc_out), objects)
        return model, native, log

    def test_prefill_and_unsupported_decode_keep_original(self):
        model, native, log = self.setup_model(); block = model.transformer.h[0]
        past = (Tensor((4, 16, 32, 96)),) * 2
        cases = [(Tensor((1, 32, 1536)), None), (Tensor((4, 1, 1536)), None),
                 (Tensor((4, 1, 1536)), (Tensor((4, 16, 0, 96)),) * 2),
                 (Tensor((4, 2, 1536)), past), (Tensor((2, 1, 1536)), past),
                 (Tensor(contiguous=False), past)]
        cpu = Tensor(); cpu.is_cuda = False; cases.append((cpu, past))
        fp16 = Tensor(); fp16.dtype = 'torch.float16'; cases.append((fp16, past))
        for x, kv in cases:
            log.clear()
            result = block(x, kv, use_cache=True, output_attentions=True)
            expected = Block([])(x, kv, use_cache=True, output_attentions=True)
            self.assertEqual(result[0].value, expected[0].value)
            self.assertIs(result[1], kv)
            self.assertEqual(log, ['fc_in', 'fc_out'])
        self.assertEqual(native.calls, [])

    def test_native_decode_and_return_contract(self):
        model, native, log = self.setup_model(); block = model.transformer.h[0]
        for batch in (1, 4, 8):
            x = Tensor((batch, 1, 1536)); past = (Tensor((batch, 16, 32, 96)),) * 2
            for use_cache in (False, True):
                for keyword in (False, True):
                    result = block(x, layer_past=past, use_cache=use_cache) if keyword else block(x, past, use_cache=use_cache)
                    expected = Block([])(x, past, use_cache=use_cache)
                    self.assertEqual(result[0].value, expected[0].value)
                    self.assertEqual(len(result), len(expected))
        self.assertEqual(log, [])
        self.assertEqual(len(native.calls), 24)
        # Later prefill cannot inherit decode state.
        block(Tensor((1, 32, 1536)))
        self.assertEqual(log, ['fc_in', 'fc_out'])

    def test_aten_control_and_native_errors(self):
        model, native, log = self.setup_model('B')
        model.transformer.h[0](Tensor(), (Tensor((4, 16, 1, 96)),) * 2)
        self.assertEqual(log, ['fc_in', 'fc_out']); self.assertEqual(native.calls, [])
        broken = SimpleNamespace(LinearPlan=lambda *a: SimpleNamespace(forward=lambda x: 1/0))
        fn = bind_mlp(MLP([]), broken, 'C')
        with self.assertRaises(ZeroDivisionError): fn(Tensor())

    def test_prefill_short_circuit_and_device_boundary(self):
        model, native, log = self.setup_model(); block = model.transformer.h[0]
        x = Tensor((1, 32, 1536))
        def forbidden(): raise AssertionError('Prefill executed decode layout checks')
        x.dim = forbidden
        block(x)
        self.assertEqual(log, ['fc_in', 'fc_out'])
        log.clear()
        wrong_device = Tensor(); wrong_device.device = 'cuda:1'
        block(wrong_device, (Tensor((4, 16, 32, 96)),) * 2)
        self.assertEqual(log, ['fc_in', 'fc_out']); self.assertEqual(native.calls, [])

    def test_reject_source_drift_and_reinstallation(self):
        with self.assertRaises(ValueError): block_forward(upstream('ProGenMLP'))
        model, native, _ = self.setup_model()
        with self.assertRaises(ValueError): install(model, native)


if __name__ == '__main__': unittest.main()
