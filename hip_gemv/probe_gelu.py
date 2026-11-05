"""Operator diagnostic: fused fc_in+gelu_new tiled kernel vs tiled GEMV followed by the accepted Triton GELU.

Requires bitwise equality (same GEMV order; GELU formula and tanh implementation must match) and reports
27-layer Graph sweep time. Random inputs with real shapes; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_tiled, gemv_tiled_gelu, library, tile_weight
    from mlp_fusion.triton_gelu import fused_gelu

    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    w = [tile_weight((torch.randn(6144, 1536, device=device, generator=gen) * 0.02).half(), 64) for _ in range(layers)]
    b = [torch.randn(6144, device=device, generator=gen) * 0.1 for _ in range(layers)]
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m, ks in ((4, 4), (8, 8)):
        rows = {}
        for scale in (0.5, 2.0, 8.0):
            x = torch.randn(m, 1536, device=device, generator=gen) * scale
            pre = torch.empty(m, 6144, device=device)
            gemv_tiled(x, w[0], b[0], 0, pre, 64, 1, ks)
            ref = fused_gelu(pre)
            got = torch.empty(m, 6144, device=device)
            gemv_tiled_gelu(x, w[0], b[0], got, ks)
            rows['scale_%g' % scale] = dict(bitwise=bool(torch.equal(ref, got)),
                                            mismatches=int((ref != got).sum()),
                                            max_abs=float((ref - got).abs().max()))
        x = torch.randn(m, 1536, device=device, generator=gen)
        pres = [torch.empty(m, 6144, device=device) for _ in range(layers)]
        outs = [torch.empty(m, 6144, device=device) for _ in range(layers)]
        rows['separate_ms'] = sweep_time(torch, lambda: [fused_gelu(gemv_tiled(x, wi, bi, 0, p, 64, 1, ks))
                                                         for wi, bi, p in zip(w, b, pres)])
        rows['fused_ms'] = sweep_time(torch, lambda: [gemv_tiled_gelu(x, wi, bi, o, ks)
                                                      for wi, bi, o in zip(w, b, outs)])
        result['rows']['B%d' % m] = rows
        print('B%d' % m, json.dumps(rows), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
