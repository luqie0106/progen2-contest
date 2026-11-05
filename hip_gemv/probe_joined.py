"""Operator diagnostic: one-launch Joined (Q [+ RoPE/KV] and MLP + GELU) vs the accepted two launches.

Requires bitwise equality of q, MLP output and written cache rows; reports 27-layer Graph sweep times.
Random inputs with real shapes; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_joined, gemv_q_rope, gemv_tiled, gemv_tiled_gelu, library, tile_weight
    from graph_dataflow_fusion.kernel import apply_rope_cache

    device, layers, rot, ks = 'cuda:0', 27, 48, 8
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    angles = torch.arange(2048, device=device, dtype=torch.float32)[:, None] * \
        (1.0 / 10000 ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))[None, :]
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=1).contiguous()
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=1).contiguous()
    wq = [tile_weight((torch.randn(4608, 1536, device=device, generator=gen) * 0.02).half(), 64).view(72, -1)
          for _ in range(layers)]
    wm = [tile_weight((torch.randn(6144, 1536, device=device, generator=gen) * 0.02).half(), 64).view(96, -1)
          for _ in range(layers)]
    bias = [torch.randn(6144, device=device, generator=gen) for _ in range(layers)]
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m, cap, rope in ((4, 544, False), (4, 544, True), (8, 288, True)):
        x = torch.randn(m, 1536, device=device, generator=gen)
        position = torch.tensor(cap // 2, device=device)
        caches = [(torch.zeros(m, 16, cap, 96, device=device), torch.zeros(m, 16, cap, 96, device=device))
                  for _ in range(layers)]
        width = 1536 if rope else 4608
        qa = [torch.empty(m, 4608, device=device) for _ in range(layers)]
        ma = [torch.empty(m, 6144, device=device) for _ in range(layers)]
        qb = [torch.empty(m, width, device=device) for _ in range(layers)]
        mb = [torch.empty(m, 6144, device=device) for _ in range(layers)]

        def accepted():
            for i in range(layers):
                if rope and m == 4:
                    # Accepted Load3 path: tiled Q GEMV, then the Triton _rope_cache kernel.
                    gemv_tiled(x, wq[i], None, 0, qa[i], 64, 1, ks)
                    q, v, k = qa[i].view(m, 1, 4608).split(1536, dim=-1)
                    shape = (m, 1, 16, 96)
                    qa[i][:, :1536].copy_(apply_rope_cache(q.view(shape), k.view(shape), v.view(shape), sin, cos,
                                                           position, *caches[i]).reshape(m, 1536))
                elif rope:
                    gemv_q_rope(x, wq[i], sin, cos, position, qa[i][:, :1536], *caches[i], ks)
                else:
                    gemv_tiled(x, wq[i], None, 0, qa[i], 64, 1, ks)
                gemv_tiled_gelu(x, wm[i], bias[i], ma[i], ks)

        def joined():
            for i in range(layers):
                gemv_joined(x, wq[i], wm[i], bias[i], qb[i], mb[i], ks,
                            (sin, cos, position, *caches[i]) if rope else None)
        accepted()
        ref_q = qa[0][:, :width].clone()
        ref_m = ma[0].clone()
        ref_k, ref_v = caches[0][0].clone(), caches[0][1].clone()
        caches[0][0].zero_()
        caches[0][1].zero_()
        joined()
        row = dict(q_bitwise=bool(torch.equal(ref_q, qb[0])), mlp_bitwise=bool(torch.equal(ref_m, mb[0])),
                   k_bitwise=bool(torch.equal(ref_k, caches[0][0])), v_bitwise=bool(torch.equal(ref_v, caches[0][1])),
                   accepted_ms=sweep_time(torch, accepted), joined_ms=sweep_time(torch, joined))
        result['rows']['B%d%s' % (m, '_rope' if rope else '')] = row
        print('B%d%s' % (m, '_rope' if rope else ''), json.dumps(row), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
