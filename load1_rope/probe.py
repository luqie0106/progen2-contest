"""Operator diagnostic: fused verifier RoPE + KV scatter vs the accepted batched._verify_rows ops.

Real Load1 shapes (B1, width 17, row buffer 288 + 16, 16 heads x 96, rotary 48) at several positions,
including padded queries past the model context. Requires bitwise equality of q, the written K/V
rows and untouched rows; reports 27-layer Graph sweep times. Random inputs; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def accepted(q, k, v, absolute, sin_t, cos_t, max_len, keys, values):
    import torch
    batch, width, heads, hd = q.shape
    rotary_width = sin_t.shape[1]
    table_positions = absolute.clamp_max(max_len - 1)
    sin = sin_t[table_positions].unsqueeze(2)
    cos = cos_t[table_positions].unsqueeze(2)
    scatter_index = absolute[:, None, :, None].expand(batch, heads, width, hd)

    def rotate(tensor):
        rotary = tensor[..., :rotary_width]
        paired = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(-2)
        return torch.cat((rotary * cos + paired * sin, tensor[..., rotary_width:]), dim=-1)
    qr = rotate(q).transpose(1, 2)
    kr = rotate(k).transpose(1, 2)
    keys.scatter_(2, scatter_index, kr)
    values.scatter_(2, scatter_index, v.transpose(1, 2))
    return qr


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from load1_rope.kernel import verify_rope

    device, layers, rot, max_len, width, cap = 'cuda:0', 27, 48, 1024, 17, 288 + 16
    gen = torch.Generator(device=device).manual_seed(0)
    angles = torch.arange(max_len, device=device, dtype=torch.float32)[:, None] * \
        (1.0 / 10000 ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))[None, :]
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=1).contiguous()
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=1).contiguous()
    result = dict(rows={})
    for start in (32, 150, 271, max_len - 10):
        bufcap = max(cap, start + width)
        qkv = [torch.randn(1, width, 3 * 1536, device=device, generator=gen) for _ in range(layers)]
        views = [tuple(t.view(1, width, 16, 96) for t in x.split(1536, dim=-1)) for x in qkv]  # q, v, k
        absolute = (torch.arange(width, device=device) + start).view(1, width).contiguous()
        ka = [torch.randn(1, 16, bufcap, 96, device=device, generator=gen) for _ in range(layers)]
        va = [torch.randn(1, 16, bufcap, 96, device=device, generator=gen) for _ in range(layers)]
        kb = [t.clone() for t in ka]
        vb = [t.clone() for t in va]
        q_ref = accepted(views[0][0], views[0][2], views[0][1], absolute, sin, cos, max_len, ka[0], va[0])
        q_got = verify_rope(views[0][0], views[0][2], views[0][1], absolute, sin, cos, max_len, kb[0], vb[0])
        row = dict(q_bitwise=bool(torch.equal(q_ref.contiguous(), q_got.contiguous())) and q_ref.stride() == q_got.stride(),
                   k_bitwise=bool(torch.equal(ka[0], kb[0])), v_bitwise=bool(torch.equal(va[0], vb[0])))
        row['accepted_ms'] = sweep_time(torch, lambda: [accepted(qq, kk, vv, absolute, sin, cos, max_len, a, b)
                                                        for (qq, vv, kk), a, b in zip(views, ka, va)])
        row['fused_ms'] = sweep_time(torch, lambda: [verify_rope(qq, kk, vv, absolute, sin, cos, max_len, a, b)
                                                     for (qq, vv, kk), a, b in zip(views, kb, vb)])
        result['rows']['start_%d' % start] = row
        print('start_%d' % start, json.dumps(row), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
