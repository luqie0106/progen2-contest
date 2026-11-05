"""Build (outside timing) and call the FP16-weight HIP GEMV through ctypes."""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess

SOURCE = Path(__file__).with_name('gemv.hip')
FLAGS = ['-O3', '-std=c++17', '-shared', '-fPIC', '-fno-fast-math', '--offload-arch=gfx936']
_LIB = None


def hip_root():
    from torch.utils.cpp_extension import ROCM_HOME
    return Path(os.environ.get('MLP_NATIVE_DTK_ROOT') or ROCM_HOME or '/opt/dtk').resolve()


def library(cache=None):
    """Compile once per source/flags hash into the cache directory and load it."""
    global _LIB
    if _LIB is not None:
        return _LIB
    key = hashlib.sha256(SOURCE.read_bytes() + repr(FLAGS).encode()).hexdigest()[:12]
    cache = Path(cache or os.environ.get('HIP_GEMV_CACHE')
                 or os.environ.get('TORCH_EXTENSIONS_DIR')
                 or Path(__file__).resolve().parents[1] / '.cache' / 'hip_gemv')
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / ('w16_gemv_%s.so' % key)
    if not binary.exists():
        staged = binary.with_suffix('.tmp.so')
        command = [str(hip_root() / 'bin' / 'hipcc'), *FLAGS, str(SOURCE), '-o', str(staged)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError('hipcc failed; no fallback\n' + result.stdout + result.stderr)
        staged.replace(binary)
    lib = ctypes.CDLL(str(binary))
    fn = lib.w16_gemv
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    _LIB = dict(fn=fn, path=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    return _LIB


def gemv(x, weight, bias, bias_start, out, config=14):
    """out[M, N] = x[M, K] @ weight[N, K].T (+ bias on columns >= bias_start), FP32 accumulate."""
    import torch
    if (x.dtype != torch.float32 or weight.dtype != torch.float16 or out.dtype != torch.float32
            or x.dim() != 2 or weight.dim() != 2 or out.dim() != 2 or x.stride(1) != 1
            or out.stride(1) != 1 or not weight.is_contiguous() or weight.shape[1] != x.shape[1]
            or tuple(out.shape) != (x.shape[0], weight.shape[0])
            or (bias is not None and (bias.dtype != torch.float32 or not bias.is_contiguous()
                                      or bias.numel() != weight.shape[0] - bias_start))):
        raise ValueError('Unsupported W16 GEMV layout; no fallback')
    lib = library()
    status = lib['fn'](x.shape[0], config, x.data_ptr(), x.stride(0), weight.data_ptr(),
                       None if bias is None else bias.data_ptr(), out.data_ptr(), out.stride(0),
                       weight.shape[0], weight.shape[1], bias_start,
                       torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('W16 GEMV launch status %d' % status)
    return out


def tile_weight(weight, cw):
    """Repack [N, K] FP16 into the gemv_tiled layout [N/cw][K/(8*nq)][nq][cw][8], nq = 64 / cw."""
    n, k = weight.shape
    nq = 64 // cw
    return weight.view(n // cw, cw, k // (8 * nq), nq, 8).permute(0, 2, 3, 1, 4).contiguous()


def gemv_tiled(x, tiled, bias, bias_start, out, cw, cols, ksplit):
    """out[M, N] = x @ W.T (+ bias) with W pre-tiled by tile_weight(W, cw)."""
    import torch
    m, k = x.shape
    n = out.shape[1]
    if (x.dtype != torch.float32 or tiled.dtype != torch.float16 or out.dtype != torch.float32
            or x.stride(1) != 1 or out.stride(1) != 1 or not tiled.is_contiguous() or tiled.numel() != n * k
            or tiled.shape[0] * cw != n or (bias is not None and bias.numel() != n - bias_start)):
        raise ValueError('Unsupported tiled W16 GEMV layout; no fallback')
    lib = library()
    fn = lib.get('tiled')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_tiled
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['tiled'] = fn
    status = fn(m, cw, cols, ksplit, x.data_ptr(), x.stride(0), tiled.data_ptr(),
                None if bias is None else bias.data_ptr(), out.data_ptr(), out.stride(0), n, k, bias_start,
                torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('Tiled W16 GEMV launch status %d' % status)
    return out


def gemv_tiled_gelu(x, tiled, bias, out, ksplit):
    """out = gelu_new(x @ W.T + bias) with W pre-tiled at cw = 64 (fused fc_in epilogue)."""
    import math
    import torch
    m, k = x.shape
    n = out.shape[1]
    if (x.dtype != torch.float32 or tiled.dtype != torch.float16 or out.dtype != torch.float32
            or x.stride(1) != 1 or out.stride(1) != 1 or not tiled.is_contiguous() or tiled.numel() != n * k
            or tiled.shape[0] * 64 != n or bias is None or bias.numel() != n or not bias.is_contiguous()):
        raise ValueError('Unsupported tiled GELU W16 GEMV layout; no fallback')
    lib = library()
    fn = lib.get('tiled_gelu')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_tiled_gelu
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['tiled_gelu'] = fn
    status = fn(m, ksplit, x.data_ptr(), x.stride(0), tiled.data_ptr(), bias.data_ptr(), out.data_ptr(),
                out.stride(0), n, k, math.sqrt(2.0 / math.pi), torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('Tiled GELU W16 GEMV launch status %d' % status)
    return out


def gemv_q_rope(x, tiled, sin, cos, position, q_out, cache_k, cache_v, ksplit, mode=0):
    """Joined Q block (4608 = q|v|k) GEMV + RoPE; q -> q_out, rotated k and v -> cache at position."""
    import torch
    m, k = x.shape
    if (x.dtype != torch.float32 or tiled.dtype != torch.float16 or x.stride(1) != 1
            or not tiled.is_contiguous() or tiled.numel() != 4608 * k
            or not (sin.is_contiguous() and cos.is_contiguous()) or sin.shape != cos.shape
            or position.dtype != torch.long or position.numel() != 1
            or q_out.dim() != 2 or q_out.shape != (m, 1536) or q_out.stride(1) != 1
            or cache_k.stride() != cache_v.stride() or cache_k.stride(3) != 1 or cache_k.shape[0] < m):
        raise ValueError('Unsupported Q+RoPE layout; no fallback')
    lib = library()
    fn = lib.get('q_rope')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_q_rope
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['q_rope'] = fn
    status = fn(m, ksplit, x.data_ptr(), x.stride(0), tiled.data_ptr(), k, sin.data_ptr(), cos.data_ptr(),
                sin.shape[1], position.data_ptr(), q_out.data_ptr(), q_out.stride(0), cache_k.data_ptr(), cache_v.data_ptr(),
                cache_k.stride(0), cache_k.stride(1), cache_k.stride(2), mode,
                torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('Q+RoPE W16 GEMV launch status %d' % status)
    return q_out


def gemv_tiled_bk(x, tiled, bias, bias_start, out, ksplit, bsplit):
    """Cross-block K split of gemv_tiled (cw = 64, cols = 1); fused last-block reduction."""
    import torch
    m, k = x.shape
    n = out.shape[1]
    if (x.dtype != torch.float32 or tiled.dtype != torch.float16 or out.dtype != torch.float32
            or x.stride(1) != 1 or out.stride(1) != 1 or not tiled.is_contiguous() or tiled.numel() != n * k
            or tiled.shape[0] * 64 != n or (bias is not None and bias.numel() != n - bias_start)):
        raise ValueError('Unsupported tiled split W16 GEMV layout; no fallback')
    lib = library()
    fn = lib.get('tiled_bk')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_tiled_bk
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['tiled_bk'] = fn
    status = fn(m, 64, ksplit, bsplit, x.data_ptr(), x.stride(0), tiled.data_ptr(),
                None if bias is None else bias.data_ptr(), out.data_ptr(), out.stride(0), n, k, bias_start,
                torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('Tiled split W16 GEMV launch status %d' % status)
    return out


def gemv_splitk(x, weight, bias, bias_start, out, partial, config, kslice):
    """Split-K variant; partial is a preallocated FP32 buffer of (K/kslice)*M*N elements."""
    import ctypes
    import torch
    m, k = x.shape
    n = weight.shape[0]
    if (x.dtype != torch.float32 or weight.dtype != torch.float16 or out.dtype != torch.float32
            or partial.dtype != torch.float32 or partial.numel() < (k // kslice) * m * n
            or x.stride(1) != 1 or out.stride(1) != 1 or not weight.is_contiguous()
            or weight.shape[1] != k or tuple(out.shape) != (m, n)
            or (bias is not None and bias.numel() != n - bias_start)):
        raise ValueError('Unsupported split-K W16 GEMV layout; no fallback')
    lib = library()
    fn = lib.get('splitk')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_splitk
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['splitk'] = fn
    status = fn(m, config, kslice, x.data_ptr(), x.stride(0), weight.data_ptr(),
                None if bias is None else bias.data_ptr(), out.data_ptr(), out.stride(0), n, k, bias_start,
                partial.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('Split-K W16 GEMV launch status %d' % status)
    return out


def gemv_tiled_bk2(x1, tiled1, x2, tiled2, bias, out, ksplit, bsplit):
    """out = x1 @ W1.T + x2 @ W2.T (+ bias) in one cross-block split launch over the concatenated K."""
    import torch
    m, k1 = x1.shape
    k2 = x2.shape[1]
    n = out.shape[1]
    if (x1.dtype != torch.float32 or x2.dtype != torch.float32 or out.dtype != torch.float32
            or tiled1.dtype != torch.float16 or tiled2.dtype != torch.float16 or x2.shape[0] != m
            or x1.stride(1) != 1 or x2.stride(1) != 1 or out.stride(1) != 1
            or not tiled1.is_contiguous() or not tiled2.is_contiguous()
            or tiled1.numel() != n * k1 or tiled2.numel() != n * k2
            or (bias is not None and (bias.numel() != n or not bias.is_contiguous()))):
        raise ValueError('Unsupported two-segment tiled W16 GEMV layout; no fallback')
    lib = library()
    fn = lib.get('tiled_bk2')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_tiled_bk2
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['tiled_bk2'] = fn
    status = fn(m, ksplit, bsplit, x1.data_ptr(), x1.stride(0), tiled1.data_ptr(), k1,
                x2.data_ptr(), x2.stride(0), tiled2.data_ptr(), k2,
                None if bias is None else bias.data_ptr(), out.data_ptr(), out.stride(0), n,
                torch.cuda.current_stream(x1.device).cuda_stream)
    if status:
        raise RuntimeError('Two-segment tiled W16 GEMV launch status %d' % status)
    return out


def gemv_joined(x, tiled_q, tiled_mlp, bias, q_out, mlp_out, ksplit, rope=None):
    """Q block (optionally with RoPE + KV stores) and MLP block (bias + gelu_new) in one launch.

    rope = (sin, cos, position, cache_k, cache_v) or None; q_out is [m, 4608] without RoPE and
    [m, 1536] (rotated q only) with RoPE.
    """
    import math
    import torch
    m, k = x.shape
    if (x.dtype != torch.float32 or tiled_q.dtype != torch.float16 or tiled_mlp.dtype != torch.float16
            or x.stride(1) != 1 or not tiled_q.is_contiguous() or not tiled_mlp.is_contiguous()
            or tiled_q.numel() != 4608 * k or tiled_mlp.numel() != 6144 * k
            or q_out.stride(1) != 1 or q_out.shape[0] != m or q_out.shape[1] != (1536 if rope else 4608)
            or mlp_out.stride(1) != 1 or tuple(mlp_out.shape) != (m, 6144)
            or bias.numel() != 6144 or not bias.is_contiguous()):
        raise ValueError('Unsupported one-launch Joined layout; no fallback')
    if rope is not None:
        sin, cos, position, cache_k, cache_v = rope
        if (not (sin.is_contiguous() and cos.is_contiguous()) or sin.shape != cos.shape
                or position.dtype != torch.long or position.numel() != 1
                or cache_k.stride() != cache_v.stride() or cache_k.stride(3) != 1 or cache_k.shape[0] < m):
            raise ValueError('Unsupported one-launch Joined RoPE layout; no fallback')
        extra = (sin.data_ptr(), cos.data_ptr(), sin.shape[1], position.data_ptr(), cache_k.data_ptr(),
                 cache_v.data_ptr(), cache_k.stride(0), cache_k.stride(1), cache_k.stride(2))
    else:
        extra = (None, None, 0, None, None, None, 0, 0, 0)
    lib = library()
    fn = lib.get('joined')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_gemv_joined
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['joined'] = fn
    status = fn(m, ksplit, int(rope is not None), x.data_ptr(), x.stride(0), tiled_q.data_ptr(), tiled_mlp.data_ptr(),
                k, bias.data_ptr(), math.sqrt(2.0 / math.pi), q_out.data_ptr(), q_out.stride(0),
                mlp_out.data_ptr(), mlp_out.stride(0), *extra, torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError('One-launch Joined W16 GEMV status %d' % status)
    return q_out, mlp_out


def attn_decode(q, k, v, position, scale, rows, splits, out=None):
    """FP32 decode attention: q [B, H, 1, 96], static k/v caches [B, H, cap, 96]; returns [B, H, 1, 96]."""
    import torch
    b, h = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty((b, h, 1, 96), device=q.device, dtype=torch.float32)
    if (q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32
            or q.shape[2:] != (1, 96) or q.stride(3) != 1 or k.stride() != v.stride()
            or k.stride(3) != 1 or k.stride(2) != 96 or k.shape[:2] != (b, h)
            or rows * splits < k.shape[2] or position.dtype != torch.long or position.numel() != 1
            or out.stride(3) != 1):
        raise ValueError('Unsupported HIP decode attention layout; no fallback')
    lib = library()
    fn = lib.get('attn')
    if fn is None:
        fn = ctypes.CDLL(lib['path']).w16_attn_decode
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib['attn'] = fn
    status = fn(q.data_ptr(), q.stride(0), q.stride(1), k.data_ptr(), v.data_ptr(), k.stride(0), k.stride(1),
                position.data_ptr(), b, h, rows, splits, float(scale), out.data_ptr(), out.stride(0), out.stride(1),
                torch.cuda.current_stream(q.device).cuda_stream)
    if status:
        raise RuntimeError('HIP decode attention status %d' % status)
    return out
