"""CPU tool tests; do not establish HIP compiler or performance correctness."""
import ast
from collections import namedtuple
from dataclasses import make_dataclass
import json
import io
from pathlib import Path
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from residual_add_experiment.common import Capture, compare
from residual_add_experiment.run import artifacts, metadata_dict
from residual_add_experiment.review import review
from residual_add_experiment.nan_probe import cases, make_inputs, tensor_bits, propagation, observe
from residual_add_experiment.extended_check import generate_bits, guarded_inputs, CANARY
from residual_add_experiment.review_extended import analyze as analyze_extended
from residual_add_experiment.review_extended import validate_regeneration
from residual_add_experiment.replay_evidence import validate_link
from residual_add_experiment.review import validate_replay_variant


class Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor, self.offset = tensor, offset

    def __add__(self, offset):
        return Pointer(self.tensor, self.offset + offset)


class Language:
    constexpr = int
    uint32 = 'uint32'
    float32 = torch.float32
    program = 0

    def program_id(self, axis):
        return self.program

    @staticmethod
    def arange(begin, end):
        return torch.arange(begin, end)

    @staticmethod
    def load(p, mask, other):
        return torch.where(mask, p.tensor[torch.where(mask, p.offset, 0)], other)

    @staticmethod
    def store(p, value, mask):
        p.tensor[p.offset[mask]] = value[mask]

    @staticmethod
    def cast(value, dtype, bitcast=False):
        if dtype == 'uint32':
            return value.view(torch.int32).to(torch.int64) & 0xffffffff
        if dtype == torch.float32 and bitcast:
            return value.to(torch.int32).view(torch.float32)
        raise ValueError('Unexpected simulation cast')

    where = staticmethod(torch.where)


class Offline(unittest.TestCase):
    def test_real_replay_requires_tested_kernel_and_runtime(self):
        kernel = 'residual_add_experiment/kernel.py'
        environment = dict(torch='2.4.1', hip='6.1', triton='target-build', device='BW', torch_config='build')
        evidence = dict(status='completed', variant='nan-right', passed_cases=60, cases=[{}] * 60,
                        provenance={'source_sha256': {kernel: 'same-kernel'}}, environment=environment)
        self.assertEqual(validate_link(evidence, {kernel: 'same-kernel'}, environment), 'same-kernel')
        with self.assertRaisesRegex(ValueError, 'Current Kernel differs'):
            validate_link(evidence, {kernel: 'changed-kernel'}, environment)
        with self.assertRaisesRegex(ValueError, 'Runtime differs'):
            validate_link(evidence, {kernel: 'same-kernel'}, dict(environment, hip='other'))
        with self.assertRaisesRegex(ValueError, 'all 60'):
            validate_link(dict(evidence, passed_cases=59), {kernel: 'same-kernel'}, environment)

    def test_reviewer_rejects_mixed_variant_or_missing_proof(self):
        with self.assertRaisesRegex(ValueError, 'variant mismatch'):
            validate_replay_variant({'variant': 'nan-right', 'artifact_gate': {'variant': 'original'}})
        with self.assertRaisesRegex(ValueError, 'Missing completed'):
            validate_replay_variant({'variant': 'nan-right', 'artifact_gate': {'variant': 'nan-right'}})
        kernel = 'residual_add_experiment/kernel.py'
        record = {'variant': 'nan-right', 'artifact_gate': {'variant': 'nan-right'},
                  'provenance': {'source_sha256': {kernel: 'exact'}},
                  'extended_evidence': {'status': 'verified', 'variant': 'nan-right', 'verified_cases': 60,
                                        'kernel_sha256': 'exact'}}
        self.assertEqual(validate_replay_variant(record), 'nan-right')

    def test_cross_version_seed_is_not_input_payload(self):
        validate_regeneration([False, False, False], False, 'random_bits')
        with self.assertRaisesRegex(ValueError, 'Generator mismatch'):
            validate_regeneration([False, True, True], True, 'random_bits')
        with self.assertRaisesRegex(ValueError, 'Generator mismatch'):
            validate_regeneration([False, True, True], False, 'extreme_pairs')
        validate_regeneration([True, True, True], True, 'finite_bits')

    def test_extended_input_families(self):
        for family in ('random_bits', 'finite_bits', 'nan_payloads', 'extreme_pairs'):
            bits = generate_bits(torch, 1536, family, 20261101)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(bits, generate_bits(torch, 1536, family, 20261101))))
            if family == 'finite_bits':
                self.assertTrue(all(bool(torch.isfinite(v.view(torch.float32)).all()) for v in bits))
            if family == 'nan_payloads':
                self.assertTrue(all(bool(torch.isnan(v.view(torch.float32)).all()) for v in bits))
                self.assertTrue(any(bool(((v.to(torch.int64) & 0x00400000) == 0).any()) for v in bits))
            inputs, bases = guarded_inputs(torch, bits, (1, 1, 1536), (1, 2, 3), 'cpu')
            for i, (v, base) in enumerate(zip(inputs, bases)):
                self.assertTrue(v.is_contiguous())
                self.assertEqual(v.storage_offset(), i + 1)
                self.assertTrue(torch.equal(v.view(torch.int32).flatten(), bits[i]))
                self.assertTrue(bool(torch.all(base[:i + 1] == CANARY)))
                self.assertTrue(bool(torch.all(base[i + 1 + 1536:] == CANARY)))

    def test_extended_reviewer_rejects_partial_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'failed.tar.gz'
            data = json.dumps({'status': 'failed'}).encode()
            with tarfile.open(path, 'w:gz') as archive:
                entry = tarfile.TarInfo('extended.example/result/result.json')
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, 'Incomplete/incorrect'):
                analyze_extended(path)

    def test_right_nan_actual_body_against_target_matrix(self):
        tree = ast.parse((ROOT / 'residual_add_experiment/kernel.py').read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                     n.name in ('_add_right_nan', '_double_add_right_nan')]
        for node in functions:
            node.decorator_list = []
        tl = Language()
        namespace = {'tl': tl}
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<actual fixed kernel body>', 'exec'), namespace)
        with tarfile.open(ROOT / 'reports/fp32-residual-layernorm/artifacts/nan-propagation.hQ4K4b.tar.gz') as archive:
            rows = json.load(archive.extractfile(next(m for m in archive.getmembers() if m.name.endswith('/result/matrix.json'))))
        for begin in range(0, len(rows), 1536):
            chunk = rows[begin:begin + 1536]
            inputs = make_inputs(torch, [tuple(int(r[k], 16) for k in ('a', 'm', 'x')) for r in chunk], 'cpu')
            output = torch.empty(1536)
            for tl.program in range(6):
                namespace['_double_add_right_nan'](*[Pointer(t.flatten()) for t in (*inputs, output)], 1536, 256)
            self.assertEqual(tensor_bits(output)[:len(chunk)], [int(r['native_y'], 16) for r in chunk])

    def test_selected_add_artifact_dependencies(self):
        md = SimpleNamespace(enable_fp_fusion=False, allow_flush_denorm=False, reorder_instr=0)
        llvm = '''%t = fadd float %a, %m
%tb = bitcast float %t to i32
%mq = or i32 %mb, 4194304
%mn = icmp ugt i32 %ma, 2139095040
%ts = select i1 %mn, i32 %mq, i32 %tb
%tf = bitcast i32 %ts to float
%y = fadd float %tf, %x
%yb = bitcast float %y to i32
%xq = or i32 %xb, 4194304
%xn = icmp ugt i32 %xa, 2139095040
%ys = select i1 %xn, i32 %xq, i32 %yb
%yf = bitcast i32 %ys to float
store float %yf, ptr %out'''
        asm = {'llir': llvm, 'amdgcn': 'v_add_f32 v0, v1, v2\nv_add_f32 v3, v0, v4'}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d), 'nan-right')['passed'])
        asm['llir'] = llvm.replace('fadd float %tf, %x', 'fadd float %a, %x')
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d), 'nan-right')['passed'])

    def test_actual_nan_right_lane_zero_conversions(self):
        with tarfile.open(ROOT / 'reports/fp32-residual-layernorm/artifacts/nan-right.ANvHcx.tar.gz') as archive:
            def read(suffix):
                return archive.extractfile(next(m for m in archive.getmembers() if m.name.endswith('/compiled/' + suffix))).read()
            md = json.loads(read('metadata.json'))
            asm = {k: read('kernel.' + k).decode() for k in ('llir', 'amdgcn')}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d), 'nan-right')['passed'])
        for bad_ir in [asm['llir'].replace('extractelement <1 x float>', 'extractelement <2 x float>'),
                       asm['llir'].replace('float %41, i64 0', 'float %41, i64 1')]:
            with tempfile.TemporaryDirectory() as d:
                self.assertFalse(artifacts(SimpleNamespace(metadata=md, asm={'llir': bad_ir, 'amdgcn': asm['amdgcn']}),
                                           Path(d), 'nan-right')['passed'])

    def test_nan_matrix_preserves_all_input_bits(self):
        matrix = cases()
        self.assertEqual(len(matrix), 4096)
        self.assertEqual(len(set(matrix)), 4096)
        for begin in range(0, len(matrix), 1536):
            rows = matrix[begin:begin + 1536]
            values = make_inputs(torch, rows, 'cpu')
            for col, t in enumerate(values):
                self.assertEqual(tuple(t.shape), (1, 1, 1536))
                self.assertEqual(tensor_bits(t)[:len(rows)], [r[col] for r in rows])
                self.assertTrue(all(v == 0 for v in tensor_bits(t)[len(rows):]))
        self.assertEqual(propagation(0x7f800123, 0xffc00001, 0x7fc00123), 'left')
        self.assertEqual(propagation(0x7fc00001, 0xff800123, 0xffc00123), 'right')
        self.assertEqual(propagation(0x7fc00001, 0x7fc00001, 0x7fc00001), 'left+right')

    def test_native_probe_intermediate_and_no_mutation(self):
        operands = make_inputs(torch, [(0x4b800000, 0x3f800000, 0xcb800000)], 'cpu')
        before = [tensor_bits(t) for t in operands]
        def cpu_candidate(a, m, x):
            return (a + m) + x, None
        outputs, _ = observe(torch, operands, cpu_candidate)
        self.assertEqual(tensor_bits(outputs['native_t'])[0], 0x4b800000)
        self.assertEqual(tensor_bits(outputs['native_y'])[0], 0)
        self.assertTrue(compare(outputs['candidate_y'], outputs['native_y'])['bitwise_equal'])
        self.assertEqual([tensor_bits(t) for t in operands], before)

    def test_bit_metrics(self):
        plus = torch.tensor([0.0], dtype=torch.float32)
        minus = torch.tensor([-0.0], dtype=torch.float32)
        r = compare(plus, minus)
        self.assertFalse(r['bitwise_equal'])
        self.assertTrue(r['allclose_rtol_1e-5_atol_1e-8_equal_nan_false'])
        self.assertEqual(r['max_ulp_finite'], 1)
        nan = torch.tensor([2143289345], dtype=torch.int32).view(torch.float32)
        self.assertTrue(compare(nan, nan)['bitwise_equal'])
        self.assertFalse(compare(nan, nan)['allclose_rtol_1e-5_atol_1e-8_equal_nan_false'])
        adjacent = torch.tensor([1065353216, 1065353217], dtype=torch.int32).view(torch.float32)
        self.assertEqual(compare(adjacent[:1], adjacent[1:])['max_ulp_finite'], 1)
        negative_nan = torch.tensor([-4194303], dtype=torch.int32).view(torch.float32)
        difference = compare(nan, negative_nan)
        self.assertEqual(difference['nan_pair_bitwise_mismatches'], 1)
        self.assertEqual(difference['finite_pair_bitwise_mismatches'], 0)
        self.assertEqual(difference['mismatch_examples'][0]['actual_bits'], '7fc00001')

    def test_actual_target_v1_llvm_artifact(self):
        path = ROOT / 'reports/fp32-residual-layernorm/artifacts/URElbB-gate-evidence.tar.gz'
        with tarfile.open(path) as archive:
            def read(suffix):
                member = next(m for m in archive.getmembers() if m.name.endswith('/compiled/' + suffix))
                return archive.extractfile(member).read()
            md = json.loads(read('metadata.json'))
            asm = {name: read('kernel.' + name).decode() for name in ('llir', 'amdgcn')}
            with tempfile.TemporaryDirectory() as d:
                self.assertTrue(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d))['passed'])
            # Same vector type with reassociation remains rejected.
            asm['llir'] = asm['llir'].replace('fadd <1 x float>', 'fadd reassoc <1 x float>')
            with tempfile.TemporaryDirectory() as d:
                self.assertFalse(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d))['passed'])

    def test_real_kernel_body_order_and_mask(self):
        tree = ast.parse((ROOT / 'residual_add_experiment/kernel.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_double_add')
        function.decorator_list = []
        tl = Language()
        namespace = {'tl': tl}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<actual kernel body>', 'exec'), namespace)
        # 1537 exercises masked tail; cancellation distinguishes left vs right association.
        a, m, x = torch.full((1537,), 2**24), torch.ones(1537), torch.full((1537,), -(2**24))
        y = torch.empty(1537)
        for tl.program in range((1537 + 255) // 256):
            namespace['_double_add'](*[Pointer(t) for t in (a, m, x, y)], 1537, 256)
        self.assertTrue(compare(y, (a + m) + x)['bitwise_equal'])
        self.assertFalse(compare(y, a + (m + x))['bitwise_equal'])

    def test_capture_second_call_and_remove_hooks(self):
        class Attention(torch.nn.Module):
            def forward(self, z):
                return (z * 2, None)
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn, self.mlp = Attention(), torch.nn.Identity()
            def forward(self, x):
                z = x + 1
                return ((self.attn(z)[0] + self.mlp(z)) + x,)
        b = Block()
        hook = Capture(b)
        b(torch.ones(1, 1, 1536))
        y = b(torch.full((1, 1, 1536), 2.0))[0]
        b(torch.full((1, 1, 1536), 9.0))
        hook.close()
        self.assertTrue(compare(hook.tensors['y'], y)['bitwise_equal'])
        self.assertTrue(torch.equal(hook.tensors['x'], torch.full_like(y, 2)))
        b(torch.zeros_like(y))
        self.assertEqual(hook.calls, 3)
        self.assertFalse(b._forward_hooks)
        self.assertFalse(b.attn._forward_hooks)

    def test_serialization_layout_and_alias(self):
        storage = torch.arange(1544, dtype=torch.float32)
        v = storage[4:1540].reshape(1, 1, 1536)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'capture.pt'
            torch.save({'x': v, 'a': v}, path)
            got = torch.load(path, weights_only=True)
        self.assertEqual(got['x'].stride(), v.stride())
        self.assertEqual(got['x'].storage_offset(), 4)
        self.assertEqual(got['x'].untyped_storage().data_ptr(), got['a'].untyped_storage().data_ptr())

    def test_artifact_rejects_reassociation(self):
        md = SimpleNamespace(enable_fp_fusion=False, allow_flush_denorm=False, reorder_instr=0)
        asm = {'llir': '%t = fadd float %a, %m\n%y = fadd float %t, %x',
               'amdgcn': 'v_add_f32 v0, v1, v2\nv_add_f32 v3, v0, v4'}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d))['passed'])
        asm['llir'] = asm['llir'].replace('fadd float', 'fadd reassoc float')
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d))['passed'])

    def test_triton_metadata_containers(self):
        expected = dict(enable_fp_fusion=False, allow_flush_denorm=False, reorder_instr=0)
        fields = list(expected)
        containers = [expected, SimpleNamespace(**expected),
                      namedtuple('KernelMetadata', fields)(**expected),
                      make_dataclass('Metadata', [(f, object) for f in fields])(**expected)]
        for value in containers:
            with self.subTest(type=type(value).__name__):
                self.assertEqual(metadata_dict(value), expected)
        md = containers[2]
        asm = {'llir': '%t = fadd float %a, %m\n%y = fadd float %t, %x',
               'amdgcn': 'v_add_f32 v0, v1, v2\nv_add_f32 v3, v0, v4'}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(artifacts(SimpleNamespace(metadata=md, asm=asm), Path(d))['passed'])
        with self.assertRaisesRegex(TypeError, 'Unsupported compiled metadata type'):
            metadata_dict(object())

    def test_nested_gpu_target_serialization(self):
        Target = make_dataclass('GPUTarget', [('backend', str), ('arch', str), ('warp_size', int)], frozen=True)
        Metadata = namedtuple('KernelMetadata', ['target', 'enable_fp_fusion', 'allow_flush_denorm', 'reorder_instr', 'nested'])
        target = Target('hip', 'gfx936', 64)
        value = Metadata(target, False, False, 0, {'targets': [target], 'pair': (1, None)})
        converted = metadata_dict(value)
        self.assertEqual(converted['target'], {'backend': 'hip', 'arch': 'gfx936', 'warp_size': 64})
        self.assertIs(converted['enable_fp_fusion'], False)
        self.assertEqual(converted['nested']['targets'][0], converted['target'])
        self.assertEqual(json.loads(json.dumps(converted, allow_nan=False)), converted)
        asm = {'llir': '%t = fadd float %a, %m\n%y = fadd float %t, %x',
               'amdgcn': 'v_add_f32 v0, v1, v2\nv_add_f32 v3, v0, v4'}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(artifacts(SimpleNamespace(metadata=value, asm=asm), Path(d))['passed'])
            saved = json.loads((Path(d) / 'compiled/metadata.json').read_text())
            self.assertEqual(saved, converted)

    def test_review_rejects_failed_capture(self):
        with tempfile.TemporaryDirectory() as d:
            capture, replay = Path(d) / 'capture', Path(d) / 'replay'
            capture.mkdir()
            replay.mkdir()
            (capture / 'result.json').write_text(json.dumps({'status': 'failed'}))
            (replay / 'result.json').write_text(json.dumps({'status': 'completed'}))
            with self.assertRaisesRegex(ValueError, 'Incomplete/failed'):
                review(capture, replay)


if __name__ == '__main__':
    unittest.main(verbosity=2)
