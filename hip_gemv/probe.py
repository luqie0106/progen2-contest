"""Operator diagnostic: HIP W16 GEMV vs accepted W16A32 Triton kernels, 27-layer Graph sweeps.

Random inputs with real weight shapes; timing and numerical distance only, not Token evidence.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIGS = (14, 24, 28, 48, 128, 148)
BK = [(ks, bs) for ks in (8, 16) for bs in (2, 4, 8)]
TILED = [(cw, cols, ks) for cw in (64, 32, 16, 8) for cols, ks in ((1, 4), (1, 8), (1, 16), (2, 4), (2, 8))]


def sweep_time(torch, fn, replays=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(3):
        graph.replay()
    samples = []
    for _ in range(replays):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return statistics.median(samples)


def main(out):
    import torch
    from w16a32 import kernel as tri
    from hip_gemv.runtime import gemv, gemv_tiled, gemv_tiled_bk, library, tile_weight

    torch.backends.cuda.matmul.allow_tf32 = False
    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    import ctypes
    packed_builtin = ctypes.CDLL(lib['path']).w16_gemv_packed_builtin()
    print('HIP_GEMV_SO', lib['path'], lib['sha256'], 'packed_builtin', packed_builtin, flush=True)
    # role: (N, K, bias length, bias_start, triton callable)
    roles = dict(
        joined=(10752, 1536, 6144, 4608, lambda x, w, b: tri.joined(x, w, b)),
        fc_out=(1536, 6144, 1536, 0, lambda x, w, b: tri.fc_out(x, w, b)),
        out_proj=(1536, 1536, 0, 1536, lambda x, w, b: tri.out_proj(x, w)))
    result = dict(device=torch.cuda.get_device_name(), so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for role, (n, k, nb, bias_start, triton_fn) in roles.items():
        w16 = [(torch.randn(n, k, device=device, generator=gen) * 0.02).half() for _ in range(layers)]
        tiles = {}
        bias = [torch.randn(nb, device=device, generator=gen) if nb else None for _ in range(layers)]
        for m in (4, 8):
            x = torch.randn(m, 1, k, device=device, generator=gen)
            x2 = x.view(m, k)
            ref = (x2.double() @ w16[0].double().t()).float()
            if bias[0] is not None:
                ref[:, bias_start:] += bias[0]
            tri_out = triton_fn(x, w16[0], bias[0])[0]
            tri_flat = (torch.cat([t.view(m, -1) for t in tri_out], dim=-1) if role == 'joined'
                        else tri_out.view(m, -1))
            row = dict(triton_ms=sweep_time(torch, lambda: [triton_fn(x, w, b) for w, b in zip(w16, bias)]),
                       triton_max_abs_vs_fp64=float((tri_flat - ref).abs().max()))
            for config in CONFIGS:
                outs = [torch.empty(m, n, device=device) for _ in range(layers)]
                gemv(x2, w16[0], bias[0], bias_start, outs[0], config)
                diff = float((outs[0] - ref).abs().max())
                ms = sweep_time(torch, lambda: [gemv(x2, w, b, bias_start, o, config)
                                                for w, b, o in zip(w16, bias, outs)])
                if config >= 100:
                    scalar = torch.empty(m, n, device=device)
                    gemv(x2, w16[0], bias[0], bias_start, scalar, config - 100)
                    bitwise = bool(torch.equal(scalar, outs[0]))
                else:
                    bitwise = None
                row['hip_c%d' % config] = dict(ms=ms, gb_s=layers * n * k * 2 / ms / 1e6, bitwise_vs_scalar=bitwise,
                                              max_abs_vs_fp64=diff,
                                              max_abs_vs_triton=float((outs[0] - tri_flat).abs().max()))
            for cw, cols, ks in TILED:
                if n % (cw * cols) or k % (8 * (64 // cw) * ks):
                    continue
                if cw not in tiles:
                    tiles.clear()
                    tiles[cw] = [tile_weight(w, cw) for w in w16]
                tiled = tiles[cw]
                outs = [torch.empty(m, n, device=device) for _ in range(layers)]
                gemv_tiled(x2, tiled[0], bias[0], bias_start, outs[0], cw, cols, ks)
                again = torch.empty(m, n, device=device)
                gemv_tiled(x2, tiled[0], bias[0], bias_start, again, cw, cols, ks)
                ms = sweep_time(torch, lambda: [gemv_tiled(x2, t, b, bias_start, o, cw, cols, ks)
                                                for t, b, o in zip(tiled, bias, outs)])
                row['hip_t%d_%d_%d' % (cw, cols, ks)] = dict(
                    ms=ms, gb_s=layers * n * k * 2 / ms / 1e6, bitwise_vs_scalar=None,
                    deterministic=bool(torch.equal(again, outs[0])),
                    max_abs_vs_fp64=float((outs[0] - ref).abs().max()),
                    max_abs_vs_triton=float((outs[0] - tri_flat).abs().max()))
            for ks, bs in BK:
                if role == 'joined' or k % (8 * ks * bs):
                    continue
                if 64 not in tiles:
                    tiles.clear()
                    tiles[64] = [tile_weight(w, 64) for w in w16]
                tiled = tiles[64]
                outs = [torch.empty(m, n, device=device) for _ in range(layers)]
                gemv_tiled_bk(x2, tiled[0], bias[0], bias_start, outs[0], ks, bs)
                again = torch.empty(m, n, device=device)
                gemv_tiled_bk(x2, tiled[0], bias[0], bias_start, again, ks, bs)
                ms = sweep_time(torch, lambda: [gemv_tiled_bk(x2, t, b, bias_start, o, ks, bs)
                                                for t, b, o in zip(tiled, bias, outs)])
                # Graph replay must also reproduce the eager result (counter reset each call).
                replay = outs[0].clone()
                gemv_tiled_bk(x2, tiled[0], bias[0], bias_start, outs[0], ks, bs)
                row['hip_b%d_%d' % (ks, bs)] = dict(
                    ms=ms, gb_s=layers * n * k * 2 / ms / 1e6, bitwise_vs_scalar=None,
                    deterministic=bool(torch.equal(again, outs[0]) and torch.equal(replay, again)),
                    max_abs_vs_fp64=float((outs[0] - ref).abs().max()),
                    max_abs_vs_triton=float((outs[0] - tri_flat).abs().max()))
            key = '%s-B%d' % (role, m)
            result['rows'][key] = row
            best = min((c for c in row if c.startswith('hip_')), key=lambda c: row[c]['ms'])
            print(key, 'triton %.3f ms' % row['triton_ms'], best, '%.3f ms %.0f GB/s' % (row[best]['ms'], row[best]['gb_s']),
                  'err hip %.2e triton %.2e' % (row[best]['max_abs_vs_fp64'], row['triton_max_abs_vs_fp64']),
                  'unsplit_best %.3f' % min(row['hip_c%d' % c]['ms'] for c in CONFIGS), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
