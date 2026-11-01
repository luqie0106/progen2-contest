"""Capture and numeric reporting helpers; no device access at import time."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def provenance():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args]).decode().strip()
    files = ['public_test.py', 'public_test_data/public_cases.json']
    files += [str(p.relative_to(ROOT)).replace('\\', '/') for directory in
              ('residual_add_experiment', 'progen2/models/progen', 'baseline', 'qkv_fp32_optimized',
               'qkv_grouped', 'attention_rope_layout', 'attention_core', 'rope_cache', 'rope_expanded',
               'rope_sdpa', 'rope_fp32_fused', 'rope_fp32_fused_mlp', 'mlp_fusion')
              for p in (ROOT / directory).glob('*.py')]
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
            'status': git('status', '--short'), 'source_sha256': {p: sha(ROOT / p) for p in sorted(files)}}


def tensor_info(t):
    return {'shape': list(t.shape), 'stride': list(t.stride()), 'storage_offset': t.storage_offset(),
            'dtype': str(t.dtype), 'device': str(t.device), 'data_ptr': t.data_ptr(),
            'storage_ptr': t.untyped_storage().data_ptr(), 'ptr_mod_256': t.data_ptr() % 256,
            'storage_bytes': t.untyped_storage().nbytes(), 'contiguous': t.is_contiguous()}


class Capture:
    """Keep original tensor references on invocation 2: no copy/sync inside hooks."""
    def __init__(self, block):
        self.calls = 0
        self.tensors = {}
        self.handles = [block.register_forward_pre_hook(self.before),
                        block.attn.register_forward_hook(self.attention),
                        block.mlp.register_forward_hook(self.mlp),
                        block.register_forward_hook(self.after)]

    def before(self, module, args):
        self.calls += 1
        if self.calls == 2:
            self.tensors['x'] = args[0].detach()

    def attention(self, module, args, output):
        if self.calls == 2:
            self.tensors['a'] = output[0].detach()

    def mlp(self, module, args, output):
        if self.calls == 2:
            self.tensors['m'] = output.detach()

    def after(self, module, args, output):
        if self.calls == 2:
            self.tensors['y'] = output[0].detach()

    def close(self):
        for h in self.handles:
            h.remove()


def compare(actual, reference):
    """CPU bit patterns, finite errors and ULP; nonfinite values reported separately."""
    import torch
    a, b = actual.detach().cpu().contiguous(), reference.detach().cpu().contiguous()
    if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError('Metric requires equal-shape FP32 tensors')
    ai, bi = a.view(torch.int32).to(torch.int64) & 0xffffffff, b.view(torch.int32).to(torch.int64) & 0xffffffff
    # Monotonic ordered integer encoding; +0/-0 are adjacent yet bitwise unequal.
    ao = torch.where(ai & 0x80000000 != 0, 0xffffffff - ai, ai + 0x80000000)
    bo = torch.where(bi & 0x80000000 != 0, 0xffffffff - bi, bi + 0x80000000)
    finite = torch.isfinite(a) & torch.isfinite(b)
    err = (a.to(torch.float64) - b.to(torch.float64)).abs()[finite]
    rel = err / b.to(torch.float64)[finite].abs().clamp_min(torch.finfo(torch.float32).tiny)
    mismatch = ai != bi
    nan_pair = torch.isnan(a) & torch.isnan(b)
    indices = mismatch.flatten().nonzero().flatten()[:16].tolist()
    return {'bitwise_equal': bool(torch.equal(ai, bi)), 'unequal_elements': int((ai != bi).sum()),
            'allclose_rtol_1e-5_atol_1e-8_equal_nan_false': bool(torch.allclose(a, b, rtol=1e-5, atol=1e-8)),
            'finite_pair_count': int(finite.sum()), 'nonfinite_actual': int((~torch.isfinite(a)).sum()),
            'nonfinite_reference': int((~torch.isfinite(b)).sum()),
            'max_abs_finite': float(err.max()) if err.numel() else None,
            'max_rel_finite': float(rel.max()) if rel.numel() else None,
            'max_ulp_finite': int((ao - bo).abs()[finite].max()) if finite.any() else None,
            'finite_pair_bitwise_mismatches': int((mismatch & finite).sum()),
            'nan_pair_bitwise_mismatches': int((mismatch & nan_pair).sum()),
            'mismatch_examples': [{'flat_index': i, 'actual_bits': f'{int(ai.flatten()[i]):08x}',
                                   'reference_bits': f'{int(bi.flatten()[i]):08x}',
                                   'both_nan': bool(nan_pair.flatten()[i])} for i in indices]}
