"""Operator diagnostic: out_proj + fc_out (+ bias) in one two-segment tiled_bk launch vs the accepted two
tiled_bk launches plus their sum, 27-layer Graph sweeps. Random inputs, real shapes; not Token evidence."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ACCEPTED = {4: (16, 2), 8: (8, 8)}
CONFIGS = {4: ((8, 4), (8, 8), (8, 10), (16, 2), (16, 4), (16, 6)),
           8: ((8, 4), (8, 8), (8, 10), (8, 12), (8, 15), (16, 4), (16, 6))}


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_tiled_bk, gemv_tiled_bk2, library, tile_weight

    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    wo = [tile_weight((torch.randn(1536, 1536, device=device, generator=gen) * 0.02).half(), 64).view(24, -1)
          for _ in range(layers)]
    wf = [tile_weight((torch.randn(1536, 6144, device=device, generator=gen) * 0.02).half(), 64).view(24, -1)
          for _ in range(layers)]
    bias = [torch.randn(1536, device=device, generator=gen) for _ in range(layers)]
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m in (4, 8):
        a = torch.randn(m, 1536, device=device, generator=gen)
        g = torch.randn(m, 6144, device=device, generator=gen)
        o1 = [torch.empty(m, 1536, device=device) for _ in range(layers)]
        o2 = [torch.empty(m, 1536, device=device) for _ in range(layers)]
        sums = [torch.empty(m, 1536, device=device) for _ in range(layers)]

        def separate():
            for i in range(layers):
                gemv_tiled_bk(a, wo[i], None, 0, o1[i], *ACCEPTED[m])
                gemv_tiled_bk(g, wf[i], bias[i], 0, o2[i], *ACCEPTED[m])
                torch.add(o1[i], o2[i], out=sums[i])
        separate()
        row = dict(separate_ms=sweep_time(torch, separate))
        base = sums[0].clone()
        for ks, bs in CONFIGS[m]:
            outs = [torch.empty(m, 1536, device=device) for _ in range(layers)]
            gemv_tiled_bk2(a, wo[0], g, wf[0], bias[0], outs[0], ks, bs)
            again = outs[0].clone()
            ms = sweep_time(torch, lambda: [gemv_tiled_bk2(a, wo[i], g, wf[i], bias[i], outs[i], ks, bs)
                                            for i in range(layers)])
            row['bk2_%d_%d' % (ks, bs)] = dict(ms=ms, deterministic=bool(torch.equal(again, outs[0])),
                                               max_abs_vs_separate=float((outs[0] - base).abs().max()))
        result['rows']['B%d' % m] = row
        best = min((k for k in row if k.startswith('bk2_')), key=lambda k: row[k]['ms'])
        print('B%d separate %.3f ms' % (m, row['separate_ms']), best, json.dumps(row[best]), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
