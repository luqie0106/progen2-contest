"""Operator diagnostic: HIP decode attention (all loads issued up front, in-kernel combine) vs the
accepted Triton split-KV kernel. Distance to FP64, determinism, Graph replay and 27-layer sweep times.
Random inputs, real shapes; not Token evidence."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ((8, 288, (64, 4), (64, 160, 287)), (4, 544, (64, 8), (64, 300, 543)))
CONFIGS = ((32, None), (64, None), (96, None), (128, None))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import attn_decode, library
    from attention_split.kernel import attention as accepted

    device, layers, scale = 'cuda:0', 27, 1 / 96 ** 0.5
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for batch, cap, (tile, splits), lengths in CASES:
        q = torch.randn(batch, 16, 1, 96, device=device, generator=gen)
        ks = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        vs = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        for length in lengths:
            pos = torch.tensor(length - 1, device=device)
            k64, v64 = ks[0][:, :, :length].double(), vs[0][:, :, :length].double()
            ref = torch.softmax((q.double() @ k64.transpose(-1, -2)) * scale, -1) @ v64
            base = accepted(q, ks[0], vs[0], pos, scale=scale, tile=tile, splits=splits)[0]
            row = dict(accepted_ms=sweep_time(torch, lambda: [accepted(q, k, v, pos, scale=scale, tile=tile, splits=splits)
                                                              for k, v in zip(ks, vs)]),
                       accepted_vs_fp64=float((base.double() - ref).abs().max()))
            for rows, _ in CONFIGS:
                n_split = -(-cap // rows)
                got = attn_decode(q, ks[0], vs[0], pos, scale, rows, n_split)
                again = attn_decode(q, ks[0], vs[0], pos, scale, rows, n_split)
                ms = sweep_time(torch, lambda: [attn_decode(q, k, v, pos, scale, rows, n_split) for k, v in zip(ks, vs)])
                after = attn_decode(q, ks[0], vs[0], pos, scale, rows, n_split)
                row['hip_r%d' % rows] = dict(ms=ms, splits=n_split, deterministic=bool(torch.equal(got, again) and torch.equal(got, after)),
                                             vs_fp64=float((got.double() - ref).abs().max()),
                                             vs_accepted=float((got - base).abs().max()))
            key = 'B%d_cap%d_len%d' % (batch, cap, length)
            result['rows'][key] = row
            best = min((c for c in row if c.startswith('hip_')), key=lambda c: row[c]['ms'])
            print(key, 'accepted %.3f ms' % row['accepted_ms'], best, json.dumps(row[best]), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
