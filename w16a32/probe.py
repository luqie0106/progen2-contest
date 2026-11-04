"""Operator diagnostic: 27-layer Graph sweeps of FP32 vs W16A32 Joined/fc_out.

Random inputs with the real weight shapes; timing only, not Token evidence.
Reports event time per sweep, logical weight GB/s, and whether num_warps=8
outputs are bitwise equal to the screened num_warps=4 W16A32 outputs.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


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
    return statistics.median(samples), samples


def main():
    import torch
    from persistent_decode.kernel import project as fp32_joined
    from fc_out_splitk4.kernel import project as fp32_fc
    from w16a32 import kernel as half

    torch.backends.cuda.matmul.allow_tf32 = False
    device, layers = 'cuda:0', 27
    gen = torch.Generator(device=device).manual_seed(0)
    jw = [torch.randn(10752, 1536, device=device, generator=gen) * 0.02 for _ in range(layers)]
    jb = [torch.randn(6144, device=device, generator=gen) for _ in range(layers)]
    fw = [torch.randn(1536, 6144, device=device, generator=gen) * 0.02 for _ in range(layers)]
    fb = [torch.randn(1536, device=device, generator=gen) for _ in range(layers)]
    jh = [w.half() for w in jw]
    fh = [w.half() for w in fw]
    result = {}
    for m in (4, 8):
        x = torch.randn(m, 1, 1536, device=device, generator=gen)
        h = torch.randn(m, 1, 6144, device=device, generator=gen)

        def joined_half(nw):
            def run():
                out = []
                for w, b in zip(jh, jb):
                    q = torch.empty((m, 1, 4608), device=device)
                    y = torch.empty((m, 1, 6144), device=device)
                    half._joined[(168,)](x, w, b, q, y, m, x.stride(0), num_warps=nw,
                                         num_stages=1, enable_fp_fusion=False)
                    out.append((q, y))
                return out
            return run

        def fc_half(nw):
            def run():
                out = []
                for w, b in zip(fh, fb):
                    p = torch.empty((4, m, 1536), device=device)
                    y = torch.empty((m, 1, 1536), device=device)
                    half._fc_partial[(24, 4)](h, w, p, m, num_warps=nw, num_stages=1, enable_fp_fusion=False)
                    half._fc_finish[((m * 1536 + 255) // 256,)](p, b, y, m, 256, num_warps=4,
                                                               num_stages=1, enable_fp_fusion=False)
                    out.append(y)
                return out
            return run

        arms = {
            'joined_fp32': (lambda: [fp32_joined(x, w, b, persistent=False, workers=168) for w, b in zip(jw, jb)],
                            sum(w.numel() * 4 for w in jw)),
            'joined_w16_nw4': (joined_half(4), sum(w.numel() * 2 for w in jh)),
            'joined_w16_nw8': (joined_half(8), sum(w.numel() * 2 for w in jh)),
            'fc_fp32': (lambda: [fp32_fc(h, w, b) for w, b in zip(fw, fb)], sum(w.numel() * 4 for w in fw)),
            'fc_w16_nw4': (fc_half(4), sum(w.numel() * 2 for w in fh)),
            'fc_w16_nw8': (fc_half(8), sum(w.numel() * 2 for w in fh)),
        }
        rows = {}
        for name, (fn, nbytes) in arms.items():
            median, samples = sweep_time(torch, fn)
            rows[name] = dict(median_ms=median, samples_ms=samples, weight_gb_s=nbytes / median / 1e6)
        a, b = joined_half(4)(), joined_half(8)()
        rows['joined_nw8_bitwise_equal'] = all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(a, b))
        a, b = fc_half(4)(), fc_half(8)()
        rows['fc_nw8_bitwise_equal'] = all(torch.equal(p, q) for p, q in zip(a, b))
        result['B%d' % m] = rows
        for name, row in rows.items():
            print('B%d' % m, name, row if isinstance(row, bool) else
                  '%.3f ms  %.0f GB/s' % (row['median_ms'], row['weight_gb_s']), flush=True)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                                       hip=torch.version.hip, result=result), indent=1))
        out.chmod(0o777)
        print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    # Both fc_out kernels reject grad-enabled calls, as in real decode.
    with torch.inference_mode():
        main()
