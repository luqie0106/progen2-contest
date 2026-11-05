"""Operator diagnostic: HIP residual + LayerNorm vs the accepted torch.compile tail (compiled_decode_tail.tail).

Reports bitwise equality of h and y (and max abs difference) and 26-call Graph sweep times at B4/B8.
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
    from hip_gemv.runtime import library, residual_ln
    from compiled_decode_tail.probe import tail

    device, layers, eps = 'cuda:0', 26, 1e-5
    gen = torch.Generator(device=device).manual_seed(0)
    lib = library()
    compiled = torch.compile(tail, backend='inductor', dynamic=False)
    result = dict(so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    for m in (4, 8):
        args = [torch.randn(m, 1, 1536, device=device, generator=gen) * s for s in (0.5, 1.0, 4.0)]
        w = torch.randn(1536, device=device, generator=gen) * 0.1 + 1
        b = torch.randn(1536, device=device, generator=gen) * 0.1
        ref_h, ref_y = compiled(*args, w, b, eps)
        h, y = torch.empty_like(ref_h), torch.empty_like(ref_y)
        residual_ln(*args, w, b, eps, h, y)
        row = dict(h_bitwise=bool(torch.equal(ref_h, h)), y_bitwise=bool(torch.equal(ref_y, y)),
                   y_mismatches=int((ref_y != y).sum()), y_max_abs=float((ref_y - y).abs().max()))
        hs = [torch.empty_like(h) for _ in range(layers)]
        ys = [torch.empty_like(y) for _ in range(layers)]
        row['compiled_ms'] = sweep_time(torch, lambda: [compiled(*args, w, b, eps) for _ in range(layers)])
        row['hip_ms'] = sweep_time(torch, lambda: [residual_ln(*args, w, b, eps, hi, yi) for hi, yi in zip(hs, ys)])
        result['rows']['B%d' % m] = row
        print('B%d' % m, json.dumps(row), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
