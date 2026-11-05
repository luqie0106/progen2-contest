"""Operator diagnostic: weight-prefetch depth (PF vectors in flight per lane) for the accepted Load2/3
GEMVs (gemv_joined with RoPE, gemv_tiled_bk2). Same per-lane FMA order, so each PF must be bitwise
equal to PF 1. 27-layer Graph sweeps; random inputs with real shapes; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JOINED_PF = (1, 4, 8, 12)
BK2 = {8: ((8, 10), (1, 4, 6, 12)), 4: ((16, 6), (1, 2, 5, 10))}


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_joined, gemv_tiled_bk2, library, tile_weight

    device, layers, rot = 'cuda:0', 27, 48
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    angles = torch.arange(2048, device=device, dtype=torch.float32)[:, None] * \
        (1.0 / 10000 ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))[None, :]
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=1).contiguous()
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=1).contiguous()
    half = lambda n, k: tile_weight((torch.randn(n, k, device=device, generator=gen) * 0.02).half(), 64).view(n // 64, -1)
    wq = [half(4608, 1536) for _ in range(layers)]
    wm = [half(6144, 1536) for _ in range(layers)]
    wo = [half(1536, 1536) for _ in range(layers)]
    wf = [half(1536, 6144) for _ in range(layers)]
    bm = [torch.randn(6144, device=device, generator=gen) for _ in range(layers)]
    bf = [torch.randn(1536, device=device, generator=gen) for _ in range(layers)]
    weight_bytes = dict(joined=layers * 10752 * 1536 * 2, bk2=layers * 1536 * 7680 * 2)
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m, cap in ((8, 288), (4, 544)):
        x = torch.randn(m, 1536, device=device, generator=gen)
        position = torch.tensor(cap // 2, device=device)
        caches = [(torch.zeros(m, 16, cap, 96, device=device), torch.zeros(m, 16, cap, 96, device=device))
                  for _ in range(layers)]
        q = [torch.empty(m, 1536, device=device) for _ in range(layers)]
        y = [torch.empty(m, 6144, device=device) for _ in range(layers)]
        row = {}
        ref = None
        for pf in JOINED_PF:
            gemv_joined(x, wq[0], wm[0], bm[0], q[0], y[0], 8, (sin, cos, position, *caches[0]), pf)
            got = (q[0].clone(), y[0].clone(), caches[0][0].clone())
            ref = ref or got
            ms = sweep_time(torch, lambda: [gemv_joined(x, wq[i], wm[i], bm[i], q[i], y[i], 8,
                                                        (sin, cos, position, *caches[i]), pf) for i in range(layers)])
            row['joined_pf%d' % pf] = dict(ms=ms, gb_s=weight_bytes['joined'] / ms / 1e6,
                                           bitwise=all(torch.equal(a, b) for a, b in zip(ref, got)))
        a = torch.randn(m, 1536, device=device, generator=gen)
        g = torch.randn(m, 6144, device=device, generator=gen)
        o = [torch.empty(m, 1536, device=device) for _ in range(layers)]
        (ks, bs), pfs = BK2[m]
        ref = None
        for pf in pfs:
            gemv_tiled_bk2(a, wo[0], g, wf[0], bf[0], o[0], ks, bs, pf)
            got = o[0].clone()
            ref = got if ref is None else ref
            ms = sweep_time(torch, lambda: [gemv_tiled_bk2(a, wo[i], g, wf[i], bf[i], o[i], ks, bs, pf) for i in range(layers)])
            row['bk2_pf%d' % pf] = dict(ms=ms, gb_s=weight_bytes['bk2'] / ms / 1e6, bitwise=bool(torch.equal(ref, got)))
        result['rows']['B%d' % m] = row
        for key, value in row.items():
            print('B%d' % m, key, json.dumps(value), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
