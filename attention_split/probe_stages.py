"""Operator diagnostic: accepted split-KV attention kernels at other Triton launch options.

num_stages > 1 lets Triton software-pipeline the K/V tile loads; the arithmetic is unchanged, so the
output is checked for bitwise equality with the accepted launch (num_warps 4, num_stages 1).
num_warps 8 may change tl.sum grouping and is reported but flagged. 27-layer Graph sweeps at real
Load2/3 shapes and lengths; random inputs; not Token evidence.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ((8, 288, 64, 4, (64, 160, 287)), (4, 544, 64, 8, (64, 300, 543)))
OPTIONS = ((4, 1), (4, 2), (4, 3), (8, 1), (8, 2))


def run(q, k, v, position, scale, tile, splits, warps, stages):
    import torch
    from attention_split.kernel import _combine, _split
    b, h = q.shape[0], q.shape[1]
    out = torch.empty((b, h, 1, 96), device=q.device, dtype=q.dtype)
    m = torch.empty((b * h * splits,), device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((b * h * splits, 128), device=q.device, dtype=torch.float32)
    _split[(b * h, splits)](q, k, v, position, m, l, acc, q.stride(0), q.stride(1), q.stride(3), *k.stride(), *v.stride(),
                            h, k.shape[2], scale, tile, splits, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    _combine[(b * h,)](m, l, acc, out, out.stride(0), out.stride(1), out.stride(3), h, splits,
                       num_warps=4, num_stages=1, enable_fp_fusion=False)
    return out


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    device, layers, scale = 'cuda:0', 27, 1 / math.sqrt(96)
    gen = torch.Generator(device=device).manual_seed(0)
    result = dict(device=torch.cuda.get_device_name(), rows={})
    for batch, cap, tile, splits, lengths in CASES:
        q = torch.randn(batch, 16, 1, 96, device=device, generator=gen)
        ks = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        vs = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        for length in lengths:
            pos = torch.tensor(length - 1, device=device)
            base = run(q, ks[0], vs[0], pos, scale, tile, splits, 4, 1)
            row = {}
            for warps, stages in OPTIONS:
                got = run(q, ks[0], vs[0], pos, scale, tile, splits, warps, stages)
                ms = sweep_time(torch, lambda: [run(q, k, v, pos, scale, tile, splits, warps, stages) for k, v in zip(ks, vs)])
                row['w%d_s%d' % (warps, stages)] = dict(ms=ms, bitwise=bool(torch.equal(base, got)))
            key = 'B%d_cap%d_len%d' % (batch, cap, length)
            result['rows'][key] = row
            print(key, json.dumps({k: (round(v['ms'], 3), v['bitwise']) for k, v in row.items()}), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
