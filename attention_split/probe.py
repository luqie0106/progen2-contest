"""Operator diagnostic: split-KV decode attention vs the accepted Tile128 _decode, 27-layer Graph sweeps.

Real shapes (B, 16 heads, capacity, 96) at several device-side lengths; timing and distance only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ((8, 288, (64, 128, 200, 287)), (4, 544, (64, 160, 300, 420, 543)))
CONFIGS = ((64, 4, False), (64, 8, False), (64, 4, True), (64, 8, True), (32, 8, True), (32, 16, True), (64, 16, True))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from long_kv_attention.kernel import attention as accepted
    from attention_split.kernel import attention as split

    device, layers, scale = 'cuda:0', 27, 1 / 96 ** 0.5
    gen = torch.Generator(device=device).manual_seed(0)
    result = dict(device=torch.cuda.get_device_name(), rows={})
    for batch, cap, lengths in CASES:
        q = torch.randn(batch, 16, 1, 96, device=device, generator=gen)
        ks = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        vs = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        for length in lengths:
            pos = torch.tensor(length - 1, device=device)
            k64, v64 = ks[0][:, :, :length].double(), vs[0][:, :, :length].double()
            ref = torch.softmax((q.double() @ k64.transpose(-1, -2)) * scale, -1) @ v64
            base = accepted(q, ks[0], vs[0], pos, scale=scale, tile=128)[0]
            row = dict(accepted_ms=sweep_time(torch, lambda: [accepted(q, k, v, pos, scale=scale, tile=128)
                                                              for k, v in zip(ks, vs)]),
                       accepted_max_abs_vs_fp64=float((base.double() - ref).abs().max()))
            for tile, splits, dyn in CONFIGS:
                got = split(q, ks[0], vs[0], pos, scale=scale, tile=tile, splits=splits, dynamic=dyn)[0]
                again = split(q, ks[0], vs[0], pos, scale=scale, tile=tile, splits=splits, dynamic=dyn)[0]
                row['split_%d_%d%s' % (tile, splits, 'd' if dyn else '')] = dict(
                    ms=sweep_time(torch, lambda: [split(q, k, v, pos, scale=scale, tile=tile, splits=splits, dynamic=dyn)
                                                  for k, v in zip(ks, vs)]),
                    deterministic=bool(torch.equal(got, again)),
                    max_abs_vs_fp64=float((got.double() - ref).abs().max()),
                    max_abs_vs_accepted=float((got - base).abs().max()))
            key = 'B%d_cap%d_len%d' % (batch, cap, length)
            result['rows'][key] = row
            best = min((c for c in row if c.startswith('split_')), key=lambda c: row[c]['ms'])
            print(key, 'accepted %.3f ms' % row['accepted_ms'], best, '%.3f ms' % row[best]['ms'],
                  'err %.2e (accepted %.2e)' % (row[best]['max_abs_vs_fp64'], row['accepted_max_abs_vs_fp64']),
                  flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
