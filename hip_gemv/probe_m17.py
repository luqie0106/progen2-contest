"""Operator diagnostic for Load1's width-17 verifier: FP32 rocBLAS F.linear vs FP16-weight tiled HIP kernels.

27-layer Graph sweeps with real shapes; timing and distance only, not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
M = 17
TILED = ((4,), (8,))
BK = ((4, 2), (4, 4), (4, 8), (8, 2), (8, 4))


def main(out):
    import torch
    from torch.nn import functional as F
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_tiled, gemv_tiled_bk, library, tile_weight

    torch.backends.cuda.matmul.allow_tf32 = False
    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    # role: (N, K, has bias)
    for role, (n, k, has_bias) in dict(joined=(10752, 1536, True), fc_out=(1536, 6144, True),
                                       out_proj=(1536, 1536, False)).items():
        w32 = [torch.randn(n, k, device=device, generator=gen) * 0.02 for _ in range(layers)]
        tiled = [tile_weight(w.half(), 64) for w in w32]
        bias = [torch.randn(n, device=device, generator=gen) if has_bias else None for _ in range(layers)]
        x = torch.randn(M, k, device=device, generator=gen)
        ref = F.linear(x.double(), w32[0].double(), None if bias[0] is None else bias[0].double()).float()
        outs = [torch.empty(M, n, device=device) for _ in range(layers)]
        row = dict(fp32_ms=sweep_time(torch, lambda: [F.linear(x, w, b) for w, b in zip(w32, bias)]),
                   fp32_max_abs_vs_fp64=float((F.linear(x, w32[0], bias[0]) - ref).abs().max()))
        for (ks,) in TILED:
            if k % (8 * ks):
                continue
            gemv_tiled(x, tiled[0], bias[0], 0, outs[0], 64, 1, ks)
            row['tiled_%d' % ks] = dict(
                ms=sweep_time(torch, lambda: [gemv_tiled(x, t, b, 0, o, 64, 1, ks) for t, b, o in zip(tiled, bias, outs)]),
                max_abs_vs_fp64=float((outs[0] - ref).abs().max()))
        for ks, bs in BK:
            if role == 'joined' or k % (8 * ks * bs):
                continue
            gemv_tiled_bk(x, tiled[0], bias[0], 0, outs[0], ks, bs)
            again = outs[0].clone()
            gemv_tiled_bk(x, tiled[0], bias[0], 0, outs[0], ks, bs)
            row['bk_%d_%d' % (ks, bs)] = dict(
                ms=sweep_time(torch, lambda: [gemv_tiled_bk(x, t, b, 0, o, ks, bs) for t, b, o in zip(tiled, bias, outs)]),
                deterministic=bool(torch.equal(again, outs[0])),
                max_abs_vs_fp64=float((outs[0] - ref).abs().max()))
        result['rows'][role] = row
        best = min((c for c in row if isinstance(row[c], dict)), key=lambda c: row[c]['ms'])
        print(role, 'fp32 %.3f ms' % row['fp32_ms'], best, '%.3f ms' % row[best]['ms'],
              'err %.2e (fp32 %.2e)' % (row[best]['max_abs_vs_fp64'], row['fp32_max_abs_vs_fp64']), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
