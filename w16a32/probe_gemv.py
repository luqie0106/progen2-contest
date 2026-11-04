"""Operator diagnostic: FMA GEMV configurations vs screened W16A32 and FP32.

27-layer Graph sweeps with real weight shapes and random inputs. Reports
median event time, logical weight GB/s and max |diff| against the screened
W16A32 tl.dot output (same FP16 weights). Timing only, not Token evidence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from w16a32.probe import sweep_time

CONFIGS = [(s, n, k) for s in (1, 2, 4) for n in (16, 32, 64) for k in (64, 128)]


def main(out):
    import torch
    from persistent_decode.kernel import project as fp32_joined
    from fc_out_splitk4.kernel import project as fp32_fc
    from w16a32 import kernel as half
    from w16a32.gemv import gemv

    torch.backends.cuda.matmul.allow_tf32 = False
    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    shapes = dict(joined=(10752, 1536, 6144, 4608), fc=(1536, 6144, 1536, 0))
    result = dict(device=torch.cuda.get_device_name(), configs={})
    for role, (n, k, nb, bias_start) in shapes.items():
        w32 = [torch.randn(n, k, device=device, generator=gen) * 0.02 for _ in range(layers)]
        w16 = [w.half() for w in w32]
        bias = [torch.randn(nb, device=device, generator=gen) for _ in range(layers)]
        for m in (4, 8):
            x = torch.randn(m, 1, k, device=device, generator=gen)
            key = '%s-B%d' % (role, m)
            if role == 'joined':
                ref32 = lambda: [fp32_joined(x, w, b, persistent=False, workers=168) for w, b in zip(w32, bias)]
                refdot = lambda: [half.joined(x, w, b) for w, b in zip(w16, bias)]
                expect = torch.cat([t.view(m, -1) for t in refdot()[0][0]], dim=-1)
            else:
                ref32 = lambda: [fp32_fc(x, w, b) for w, b in zip(w32, bias)]
                refdot = lambda: [half.fc_out(x, w, b) for w, b in zip(w16, bias)]
                expect = refdot()[0][0].view(m, -1)
            rows = {}
            for name, fn, nbytes in (('fp32', ref32, 4), ('w16_dot', refdot, 2)):
                median, _ = sweep_time(torch, fn)
                rows[name] = dict(median_ms=median, weight_gb_s=layers * n * k * nbytes / median / 1e6)
            for s, bn, bk in CONFIGS:
                if k % (s * bk):
                    continue
                name = 'fma_s%d_n%d_k%d' % (s, bn, bk)
                try:
                    got = gemv(x.view(m, k), w16[0], bias[0], bias_start, s, bn, bk)[0]
                    median, _ = sweep_time(torch, lambda: [gemv(x.view(m, k), w, b, bias_start, s, bn, bk)
                                                           for w, b in zip(w16, bias)])
                except Exception as exc:  # record compile/resource failures per config
                    rows[name] = dict(error=repr(exc)[:200])
                    continue
                rows[name] = dict(median_ms=median, weight_gb_s=layers * n * k * 2 / median / 1e6,
                                  max_abs_vs_w16_dot=float((got - expect).abs().max()))
            result['configs'][key] = rows
            best = min((v['median_ms'], c) for c, v in rows.items() if 'median_ms' in v)
            print(key, 'fp32 %.3f' % rows['fp32']['median_ms'], 'w16_dot %.3f' % rows['w16_dot']['median_ms'],
                  'best', best[1], '%.3f ms' % best[0],
                  'diff', rows[best[1]].get('max_abs_vs_w16_dot'), flush=True)
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
