"""Compile once before capture; no tuning, copies or CPU fallback."""
import hashlib
import os
from pathlib import Path


def load_kernel():
    import torch
    from torch.utils.cpp_extension import load
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('Real HIP/DCU required')
    source = Path(__file__).with_name('kernel.cu')
    flags = ['-O3', '-std=c++17', '-fno-fast-math', '-ffp-contract=off']
    name = 'progen_decode_attention_' + hashlib.sha256(source.read_bytes()+repr(flags).encode()).hexdigest()[:12]
    cache = Path(os.environ['TORCH_EXTENSIONS_DIR']) / name
    cache.mkdir(parents=True, exist_ok=True)
    return load(name=name, sources=[str(source)], build_directory=str(cache),
                extra_cflags=['-O3', '-std=c++17'], extra_cuda_cflags=flags, verbose=True)


def attention(native, q, k, v, visible, position, scale, out=None):
    import torch
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    native.forward(q, k, v, visible, position, out, scale)
    return out
