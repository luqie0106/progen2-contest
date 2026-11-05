"""Operator diagnostic: one-launch split-KV attention (combine by last-arriving split) vs the accepted
two-launch attention_split kernel. Bitwise equality and 27-layer Graph sweep times (Graph replay
also exercises the counter reset). Random inputs, real shapes; not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ((8, 288, 64, 4, (64, 160, 287)), (4, 544, 64, 8, (64, 300, 543)))


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from attention_split.kernel import attention as accepted
    from attention_fused.kernel import attention as fused

    device, layers, scale = 'cuda:0', 27, 1 / 96 ** 0.5
    gen = torch.Generator(device=device).manual_seed(0)
    result = dict(device=torch.cuda.get_device_name(), rows={})
    for batch, cap, tile, splits, lengths in CASES:
        q = torch.randn(batch, 16, 1, 96, device=device, generator=gen)
        ks = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        vs = [torch.randn(batch, 16, cap, 96, device=device, generator=gen) for _ in range(layers)]
        counter = torch.zeros(batch * 16, dtype=torch.int32, device=device)
        for length in lengths:
            pos = torch.tensor(length - 1, device=device)
            base = accepted(q, ks[0], vs[0], pos, scale=scale, tile=tile, splits=splits)[0]
            got = fused(q, ks[0], vs[0], pos, counter, scale=scale, tile=tile, splits=splits)[0]
            again = fused(q, ks[0], vs[0], pos, counter, scale=scale, tile=tile, splits=splits)[0]
            row = dict(bitwise=bool(torch.equal(base, got)), repeat_bitwise=bool(torch.equal(got, again)),
                       max_abs=float((base - got).abs().max()),
                       accepted_ms=sweep_time(torch, lambda: [accepted(q, k, v, pos, scale=scale, tile=tile, splits=splits)
                                                              for k, v in zip(ks, vs)]),
                       fused_ms=sweep_time(torch, lambda: [fused(q, k, v, pos, counter, scale=scale, tile=tile, splits=splits)
                                                           for k, v in zip(ks, vs)]))
            after = fused(q, ks[0], vs[0], pos, counter, scale=scale, tile=tile, splits=splits)[0]
            torch.cuda.synchronize()
            row['after_graph_bitwise'] = bool(torch.equal(base, after))
            row['counter_clean'] = bool((counter == 0).all())
            key = 'B%d_cap%d_len%d' % (batch, cap, length)
            result['rows'][key] = row
            print(key, json.dumps(row), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
