"""Diagnostic: does the Joined projection gain from more blocks in flight?

Times the accepted one-launch Joined (168 blocks) against the existing cross-block K split kernel
gemv_tiled_bk on the same Q (4608) and MLP (6144) weights, BSPLIT 2/4/8 (2-8x the blocks), both
without epilogue. Uses only existing kernels; timing only (different summation order), not Token
evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BK = {8: ((8, 2), (8, 4), (8, 8), (16, 2), (16, 4)), 4: ((8, 2), (8, 4), (8, 8), (16, 2), (16, 4))}


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_joined, gemv_tiled_bk, library, tile_weight

    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    half = lambda n: tile_weight((torch.randn(n, 1536, device=device, generator=gen) * 0.02).half(), 64).view(n // 64, -1)
    wq = [half(4608) for _ in range(layers)]
    wm = [half(6144) for _ in range(layers)]
    bias = [torch.randn(6144, device=device, generator=gen) for _ in range(layers)]
    nbytes = layers * 10752 * 1536 * 2
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m in (8, 4):
        x = torch.randn(m, 1536, device=device, generator=gen)
        q = [torch.empty(m, 4608, device=device) for _ in range(layers)]
        y = [torch.empty(m, 6144, device=device) for _ in range(layers)]
        row = {}
        ms = sweep_time(torch, lambda: [gemv_joined(x, wq[i], wm[i], bias[i], q[i], y[i], 8) for i in range(layers)])
        row['joined_168_blocks'] = dict(ms=ms, gb_s=nbytes / ms / 1e6)
        for ks, bs in BK[m]:
            ms = sweep_time(torch, lambda: [(gemv_tiled_bk(x, wq[i], None, 0, q[i], ks, bs),
                                             gemv_tiled_bk(x, wm[i], None, 0, y[i], ks, bs)) for i in range(layers)])
            row['bk_%d_%d' % (ks, bs)] = dict(ms=ms, gb_s=nbytes / ms / 1e6, blocks=168 * bs)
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
