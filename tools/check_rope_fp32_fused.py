#!/usr/bin/env python3
"""CPU source-body simulation or explicit HIP tensor/artifact checks; no model run."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from contextlib import nullcontext
from unittest.mock import patch
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from rope_expanded.core import ExpandedRopeTables
from rope_fp32_fused.core import FusedRopeTables
from rope_fusion_artifacts import check_artifacts, save_compiled


class Pointer:
    """CPU-only emulation of Triton's view-adjusted tensor pointers."""
    def __init__(self, tensor, offset=None):
        self.storage = torch.as_strided(tensor, (tensor.untyped_storage().nbytes() // 4,), (1,), 0)
        self.offset = tensor.storage_offset() if offset is None else offset

    def __add__(self, offset):
        result = object.__new__(Pointer)
        result.storage = self.storage
        result.offset = self.offset + offset
        return result


class CPULanguage:
    constexpr = int
    # Signed storage has identical 32-bit XOR semantics; Torch 2.1 has no uint32.
    uint32 = torch.int32
    float32 = torch.float32

    @staticmethod
    def cast(value, dtype, bitcast=False):
        return value.view(dtype) if bitcast else value.to(dtype)
    program = 0

    def program_id(self, axis):
        assert axis == 0
        return self.program

    @staticmethod
    def arange(start, stop):
        return torch.arange(start, stop)

    @staticmethod
    def where(condition, yes, no):
        return torch.where(condition, yes, no)

    @staticmethod
    def load(pointer, mask, other):
        index = torch.where(mask, pointer.offset, 0)
        return torch.where(mask, pointer.storage[index], other)

    @staticmethod
    def store(pointer, value, mask):
        pointer.storage[pointer.offset[mask]] = value[mask]


def cpu_kernel():
    """Execute the actual kernel AST, without importing or pretending to compile Triton."""
    path = ROOT / 'rope_fp32_fused/kernel.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_rotary_kernel')
    function.decorator_list = []
    # Catch accidental offset specialization, which would compile each decode token.
    offset_arg = next(a for a in function.args.args if a.arg == 'OFFSET')
    assert offset_arg.annotation is None, 'OFFSET must be runtime data, not constexpr'
    language = CPULanguage()
    namespace = {'tl': language}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(path), 'exec'), namespace)
    kernel = namespace['_rotary_kernel']

    def apply(x, sin, cos, offset):
        output = torch.empty(x.shape, dtype=torch.float32)
        block = 256
        for program in range((x.numel() + block - 1) // block):
            language.program = program
            kernel(Pointer(x), Pointer(sin), Pointer(cos), Pointer(output),
                   *x.stride(), *sin.stride(), *cos.stride(), *x.shape, offset, block)
        return output, None
    return apply


def cases(device):
    # Medium model Q/K layouts plus small dimensions, masked tails, chunk and full-head rotation.
    specs = [(1, 32, 16, 48), (8, 32, 16, 48), (4, 32, 16, 48), (4, 512, 16, 48),
             (1, 1, 16, 48), (8, 1, 16, 48), (4, 1, 16, 48),
             (1, 3, 3, 2), (8, 3, 2, 4), (2, 5, 3, 8), (1, 2, 16, 96)]
    for b, s, h, r in specs:
        tables = ExpandedRopeTables([(r, device)], 1024)
        # Q and K generated independently; table lookup retains baseline behavior.
        for role, offset in (('K', 0), ('Q', 7)):
            width = 96 if r in (48, 96) else 2 * r
            base = torch.randn(b, s, h, width, device=device)
            x = base[..., :r]  # actual medium partial/full-head layout
            pair = tables.fixed_pos_embedding(x, seq_len=offset + s)
            yield f'model-{b}-{s}-{h}-{r}-{role}', x, pair, offset
    for r in (2, 8, 48, 96):
        x = torch.randn(4, 2, 3, 2 * r + 1, device=device)[1:, :, :, 1:2*r+1:2]
        pair = ExpandedRopeTables([(r, device)], 32).fixed_pos_embedding(x, seq_len=12)
        # Independent strides/offsets for sin/cos; no contiguous-table assumption.
        sin = torch.zeros(15, r * 2 + 1, device=device)[1:13, 1:2*r+1:2]
        cos = torch.zeros(r * 3 + 1, 15, device=device)[1:3*r+1:3, 2:14].T
        sin.copy_(pair[0]); cos.copy_(pair[1])
        yield f'strided-tables-{r}', x, (sin, cos), 9
        broadcast = torch.randn(1, 3, 1, r, device=device).expand(8, 3, 4, r)
        yield f'broadcast-{r}', broadcast, pair, 7
        permuted = torch.randn(3, 2, 4, r, device=device).permute(1, 2, 0, 3)
        yield f'permuted-{r}', permuted, pair, 5

    for sequence, offset in ((1, 1023), (5, 1019)):
        x = torch.randn(1, sequence, 16, 96, device=device)[..., :48]
        pair = ExpandedRopeTables([(48, device)], 1024).fixed_pos_embedding(x, seq_len=1024)
        yield f'end-of-table-{sequence}', x, pair, offset

    # Four opposite-sign cancellation pairs distinguish a rounded product from FMA.
    eps = 2**-23
    x = torch.tensor([1+eps, 1., 1-eps, 1., -(1+eps), -1., -(1-eps), -1.],
                     dtype=torch.float32, device=device).view(1, 1, 1, 8)
    sin = torch.ones(1, 8, device=device)
    cos = torch.tensor([[1-eps, 1., 1+eps, 1., 1-eps, 1., 1+eps, 1.]], device=device)
    exact_even = x.double()[..., ::2] * cos.double()[..., ::2] - x.double()[..., 1::2]
    rounded_even = x[..., ::2] * cos[..., ::2] - x[..., 1::2]
    assert bool((exact_even != rounded_even.double()).all())
    yield 'fma-cancellation', x, (sin, cos), 0
    # Exhaust every pair of these finite values, including signed zero and the
    # smallest/largest subnormal. No NaN payload equivalence is asserted.
    values = edge_values()
    x = torch.tensor([v for a in values for b in values for v in (a, b)],
                     dtype=torch.float32, device=device).view(1, 1, 1, -1)
    for sin_value, cos_value in ((0., -0.), (-0., 0.), (0.5, 0.5), (1., 1.)):
        sin = torch.full((1, x.shape[-1]), sin_value, device=device)
        cos = torch.full_like(sin, cos_value)
        yield f'edges-{sin_value!r}-{cos_value!r}', x, (sin, cos), 0


def edge_values():
    return [0., -0., 2**-149, -2**-149, 2**-148, -2**-148,
            2**-126 - 2**-149, -(2**-126 - 2**-149), 2**-126, -2**-126,
            2**120, -2**120, 1., -1., 1 + 2**-23, -(1 + 2**-23)]


def check_sign_path():
    # Execute the exact sign-selection AST separately so final +0 cannot hide a
    # wrong rotated -0. This remains a CPU semantics check, even in --device cuda:0.
    path = ROOT / 'rope_fp32_fused/kernel.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_rotary_kernel')
    names = {'even', 'partner_bits', 'sign_mask', 'rotated'}
    body = [n for n in function.body if isinstance(n, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    assert len(body) == 4
    module = ast.Module(body=body, type_ignores=[])
    # Both lane parities see each sign/value; directly assert +0 -> -0 and reverse.
    partner = torch.tensor([v for v in edge_values() for _ in (0, 1)], dtype=torch.float32)
    rotary = torch.arange(partner.numel())
    namespace = dict(tl=CPULanguage(), partner=partner, rotary=rotary)
    exec(compile(module, str(path), 'exec'), namespace)
    expected = torch.where((rotary & 1) == 0, -partner, partner)
    actual = namespace['rotated']
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))
    assert torch.signbit(actual[0]) and not torch.signbit(actual[2])
    wrong_sub = torch.where((rotary & 1) == 0, torch.zeros_like(partner) - partner, partner)
    assert not torch.equal(expected.view(torch.int32), wrong_sub.view(torch.int32))
    return {'purpose': 'CPU_raw_sign_selection_not_HIP', 'finite_values': len(edge_values()),
            'lane_checks': partner.numel(), 'bitwise_equal': True, 'nan_payload_tested': False}


def compare(reference, actual):
    a, b = reference.detach().cpu().contiguous(), actual.detach().cpu().contiguous()
    error = (a.double() - b.double()).abs()
    return {'torch_equal': torch.equal(a, b),
            'bitwise_equal': torch.equal(a.view(torch.int32), b.view(torch.int32)),
            'max_absolute_error': error.max().item(),
            'max_relative_error': (error / a.double().abs().clamp_min(1e-12)).max().item(),
            'signed_zero_mismatches': int(((a == 0) & (b == 0) & (torch.signbit(a) != torch.signbit(b))).sum())}


def check_gate():
    metadata = dict(enable_fp_fusion=False, allow_flush_denorm=False, reorder_instr=0)
    asm = dict(llir='%a = fmul float %x, %c\n%b = fmul float %r, %s\n%y = fadd float %a, %b',
               amdgcn='v_mul_f32 v0, v1, v2\nv_add_f32 v0, v0, v3')
    assert check_artifacts(asm, metadata)['passed']
    assert not check_artifacts({}, metadata)['passed']
    for instruction in ('v_fma_f32 v0, v1, v2, v3', 'v_fmac_f32 v0, v1, v2', 'v_mad_f32 v0, v1, v2, v3',
                        'v_fma_f32_e64 v0, v1, v2, v3', 'v_fmac_f32_e32 v0, v1, v2'):
        assert not check_artifacts(dict(asm, amdgcn=instruction), metadata)['passed']
    for instruction in ('v_sub_f32 v1, 0, v5', 'v_sub_f32_e32 v1, 0, v5', 'v_sub_f32_e64 v1, 0, v5'):
        assert not check_artifacts(dict(asm, amdgcn=instruction), metadata)['passed']
    sub_ir = asm['llir'] + '\n%neg = fsub float 0.000000e+00, %partner'
    assert not check_artifacts(dict(asm, llir=sub_ir), metadata)['passed']
    for intrinsic in ('llvm.fma.f32', 'llvm.fmuladd.f32'):
        assert not check_artifacts(dict(asm, llir=asm['llir'] + '\ncall float @' + intrinsic), metadata)['passed']
    for flag in ('fast', 'contract', 'reassoc', 'nsz', 'nnan', 'ninf', 'afn', 'arcp'):
        assert not check_artifacts(dict(asm, llir=asm['llir'].replace('fmul float', f'fmul {flag} float')), metadata)['passed']
        assert not check_artifacts(dict(asm, llir=asm['llir'] + f'\n%n = fneg {flag} float %partner'), metadata)['passed']
    assert not check_artifacts(asm, dict(metadata, enable_fp_fusion=True))['passed']



def check_launcher():
    # Test the actual host wrapper AST with a recording launcher, never a device fallback.
    path = ROOT / 'rope_fp32_fused/kernel.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'launch_rotary')
    calls = []
    class Recorder:
        def __getitem__(self, grid):
            def run(*args, **options):
                calls.append((grid, args, options))
                return 'compiled-handle'
            return run
    namespace = {'triton': SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
                 '_rotary_kernel': Recorder()}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    fake_torch = SimpleNamespace(empty=torch.empty, float32=torch.float32,
                                 cuda=SimpleNamespace(device=lambda device: nullcontext()))
    x = torch.randn(2, 3, 4, 16)[..., :8]
    sin, cos = torch.randn(10, 8), torch.randn(10, 8)
    with patch.dict(sys.modules, {'torch': fake_torch}):
        output, compiled = namespace['launch_rotary'](x, sin, cos, 5)
    assert compiled == 'compiled-handle' and len(calls) == 1
    grid, args, options = calls[0]
    assert grid == ((x.numel() + 255) // 256,)
    assert output.is_contiguous() and output.shape == x.shape
    assert args[4:] == (*x.stride(), *sin.stride(), *cos.stride(), *x.shape, 5, 256)
    assert options == dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
                           allow_flush_denorm=False, reorder_instr=0)


def check_installer():
    from check_rope_cache import upstream_attention
    from rope_fp32_fused.core import install_fused_rope_cache
    from torch import nn
    attention, _ = upstream_attention()
    config = SimpleNamespace(max_position_embeddings=32, attn_pdrop=0., resid_pdrop=0.,
                             hidden_size=64, num_attention_heads=8, rotary_dim=4)
    module = attention(config).eval()
    state = {k: v.clone() for k, v in module.state_dict().items()}
    tables, count = install_fused_rope_cache(nn.ModuleList([module]), attention, 32)
    assert count == 1 and isinstance(tables, FusedRopeTables)
    bound = module.forward.__func__.__globals__['apply_rotary_pos_emb']
    assert bound.__self__ is tables
    assert all(torch.equal(state[k], v) for k, v in module.state_dict().items())
    x = torch.zeros(1, 1, 8, 4)
    try:
        bound(x, tables.fixed_pos_embedding(x))
    except RuntimeError as error:
        assert 'HIP' in str(error)
    else:
        raise AssertionError('CPU must fail explicitly; no product CPU fallback')
    from rope_expanded.solution import Solution as Parent
    from rope_fp32_fused.solution import Solution
    assert Solution.generate is Parent.generate
    assert Solution.reset is Parent.reset



def check_attention_simulation():
    from check_rope_cache import upstream_attention, capture_forward
    from attention_core.core import install_sdpa
    from rope_expanded.core import install_expanded_rope_cache
    from rope_fp32_fused.core import install_fused_rope_cache
    attention, _ = upstream_attention()
    apply = cpu_kernel()
    count = 0
    for rotary in (None, 4, 8):
        for batch in (1, 8):
            config = SimpleNamespace(max_position_embeddings=32, attn_pdrop=0., resid_pdrop=0.,
                                     hidden_size=64, num_attention_heads=8, rotary_dim=rotary)
            reference = attention(config).eval()
            candidate = copy.deepcopy(reference)
            # Only in this test: emulate the kernel body inside the instance binding.
            with patch.object(FusedRopeTables, 'apply_rotary_pos_emb',
                              lambda self, x, pair, offset=0: apply(x, *pair, offset)[0]):
                install_expanded_rope_cache(reference, attention, 32)
                install_fused_rope_cache(candidate, attention, 32)
                install_sdpa(reference, attention)
                install_sdpa(candidate, attention)
                ref_past = cand_past = None
                for length in (3, 1, 2):
                    hidden = torch.randn(batch, length, 64)
                    expected = capture_forward(reference, hidden, ref_past)
                    actual = capture_forward(candidate, hidden, cand_past)
                    for stage in expected:
                        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                                   for a, b in zip(expected[stage], actual[stage])), stage
                    ref_past, cand_past = expected['present'], actual['present']
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--output', type=Path, required=True, help='New directory, never reuse old results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'running', 'device': args.device, 'torch': torch.__version__,
              'hip': torch.version.hip, 'cases': [], 'artifacts': [],
              'purpose': 'CPU_source_body_simulation' if args.device == 'cpu' else 'HIP_tensor_and_compiled_arithmetic_check',
              'full_generation_tested': False,
              'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
              'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short', '--branch'], text=True).strip(),
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [*(ROOT / 'rope_fp32_fused').glob('*.py'), Path(__file__),
                                          ROOT / 'tools/rope_fusion_artifacts.py', ROOT / 'rope_expanded/core.py']}}
    compiled_keys = set()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(120)
        check_gate()
        result['raw_sign_path'] = check_sign_path()
        check_launcher()
        if args.device == 'cpu':
            check_installer()
            with torch.backends.cuda.sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False):
                result['simulated_attention_forwards'] = check_attention_simulation()
            apply = cpu_kernel()
        else:
            if torch.version.hip is None or not torch.cuda.is_available():
                raise RuntimeError('Requires actual HIP DCU; no fallback')
            from rope_fp32_fused.kernel import launch_rotary
            apply = launch_rotary
            result['device_properties'] = str(torch.cuda.get_device_properties(0))
        device = torch.device(args.device)
        reference_tables = ExpandedRopeTables([], 1024)
        candidate_tables = FusedRopeTables([], 1024)
        with torch.inference_mode():
            for name, x, pair, offset in cases(device):
                reference = reference_tables.apply_rotary_pos_emb(x, pair, offset)
                actual, compiled = apply(x, *pair, offset)
                row = dict(name=name, shape=list(x.shape), stride=list(x.stride()),
                           storage_offset=x.storage_offset(), position_offset=offset,
                           sin_stride=list(pair[0].stride()), cos_stride=list(pair[1].stride()),
                           dtype=str(actual.dtype), **compare(reference, actual))
                result['cases'].append(row)
                print(json.dumps(row), flush=True)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    key = hashlib.sha256(repr((compiled.metadata, compiled.asm.get('llir'))).encode()).hexdigest()
                    if key not in compiled_keys:
                        folder = args.output / f'kernel-{len(compiled_keys):03d}'
                        assessment = save_compiled(compiled, folder)
                        result['artifacts'].append(dict(path=folder.name, **assessment))
                        compiled_keys.add(key)
                    # Exercise the product binding and its validation on the same tensor.
                    bound = candidate_tables.apply_rotary_pos_emb(x, pair, offset)
                    assert torch.equal(actual.view(torch.int32), bound.view(torch.int32))
                assert actual.dtype == x.dtype and actual.device == x.device and actual.is_contiguous()
                assert row['bitwise_equal'], f'RoPE bits differ: {name}'
        result['case_count'] = len(result['cases'])
        result['max_absolute_error'] = max(x['max_absolute_error'] for x in result['cases'])
        result['max_relative_error'] = max(x['max_relative_error'] for x in result['cases'])
        result['status'] = 'passed'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(f"Saved {args.output}/result.json; {result['status']}; no full generation or benchmark.", flush=True)


if __name__ == '__main__':
    main()
