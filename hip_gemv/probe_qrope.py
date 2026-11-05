"""Operator diagnostic: fused Joined-Q GEMV + RoPE + KV store vs accepted tiled GEMV then _rope_cache.

Requires bitwise equality of q and the written cache rows; reports 27-layer Graph sweep times.
Random inputs with real shapes and the model's sin/cos tables; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import gemv_q_rope, gemv_tiled, library, tile_weight
    from graph_dataflow_fusion.kernel import apply_rope_cache

    device, layers, rot = 'cuda:0', 27, 48
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    max_len = 2048
    angles = torch.arange(max_len, device=device, dtype=torch.float32)[:, None] * \
        (1.0 / 10000 ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))[None, :]
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=1).contiguous()
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=1).contiguous()
    w = [tile_weight((torch.randn(4608, 1536, device=device, generator=gen) * 0.02).half(), 64) for _ in range(layers)]
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m, ks, cap in ((4, 4, 544), (4, 8, 544), (8, 8, 288)):
        x = torch.randn(m, 1536, device=device, generator=gen)
        rows = {}
        for pos in (0, 31, cap - 1):
            position = torch.tensor(pos, device=device)
            qkv = torch.empty(m, 1, 4608, device=device)
            gemv_tiled(x, w[0], None, 0, qkv.view(m, 4608), 64, 1, ks)
            q, v, k = qkv.split(1536, dim=-1)
            shape = (m, 1, 16, 96)
            ck = torch.zeros(m, 16, cap, 96, device=device)
            cv = torch.zeros_like(ck)
            ref_q = apply_rope_cache(q.view(shape), k.view(shape), v.view(shape), sin, cos, position, ck, cv)
            for mode in (0, 1, 2):
                got_q = torch.empty(m, 1, 16, 96, device=device)
                gk, gv = torch.zeros_like(ck), torch.zeros_like(cv)
                gemv_q_rope(x, w[0], sin, cos, position, got_q.view(m, 1536), gk, gv, ks, mode)
                rows['pos_%d_mode%d' % (pos, mode)] = '%s%s%s' % tuple(
                    'qkv'[i] if e else '-' for i, e in enumerate((torch.equal(ref_q.contiguous(), got_q),
                                                                  torch.equal(ck, gk), torch.equal(cv, gv))))
        position = torch.tensor(cap // 2, device=device)
        caches = [(torch.zeros(m, 16, cap, 96, device=device), torch.zeros(m, 16, cap, 96, device=device))
                  for _ in range(layers)]
        qkvs = [torch.empty(m, 1, 4608, device=device) for _ in range(layers)]
        shape = (m, 1, 16, 96)

        def separate():
            for wi, qkv, (ck, cv) in zip(w, qkvs, caches):
                gemv_tiled(x, wi, None, 0, qkv.view(m, 4608), 64, 1, ks)
                q, v, k = qkv.split(1536, dim=-1)
                apply_rope_cache(q.view(shape), k.view(shape), v.view(shape), sin, cos, position, ck, cv)
        qouts = [torch.empty(m, 1, 16, 96, device=device) for _ in range(layers)]
        rows['separate_ms'] = sweep_time(torch, separate)
        rows['fused_ms'] = sweep_time(torch, lambda: [gemv_q_rope(x, wi, sin, cos, position, qo.view(m, 1536), ck, cv, ks)
                                                      for wi, qo, (ck, cv) in zip(w, qouts, caches)])
        result['rows']['B%d_ks%d' % (m, ks)] = rows
        print('B%d_ks%d' % (m, ks), json.dumps(rows), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
