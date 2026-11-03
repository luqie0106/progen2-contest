"""Local residual + next LayerNorm probe; no model or Graph integration."""
import json
import os
from pathlib import Path
import statistics
import subprocess

import torch
from torch.nn import functional as F
from torch.profiler import profile, ProfilerActivity


def tail(attention, mlp, residual, weight, bias, eps):
    h = (attention + mlp) + residual
    return h, F.layer_norm(h, (h.shape[-1],), weight, bias, eps)


def main():
    out = Path(os.environ['TAIL_RUN'])
    cfg = json.loads(Path('progen2/checkpoints/progen2-medium/config.json').read_text())
    width, eps = cfg['n_embd'], cfg['layer_norm_epsilon']
    torch.manual_seed(1234)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('A HIP device is required')
    compiled = torch.compile(tail, backend='inductor', fullgraph=True, dynamic=False)
    result = {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'torch': torch.__version__, 'hip': torch.version.hip,
              'device': torch.cuda.get_device_name(0), 'width': width, 'eps': eps,
              'cases': []}
    for batch in (1, 4, 8):
        args = tuple(torch.randn((batch, 1, width), device='cuda') for _ in range(3)) + (
            torch.randn(width, device='cuda'), torch.randn(width, device='cuda'), eps)
        eager = tail(*args)
        candidate = compiled(*args)
        torch.cuda.synchronize()
        diffs = [float((a-b).abs().max().item()) for a, b in zip(eager, candidate)]
        close = all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(eager, candidate))
        graphs = []
        graph_outputs = []
        for fn in (tail, compiled):
            for _ in range(3):
                fn(*args)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = fn(*args)
            graph.replay()
            torch.cuda.synchronize()
            graphs.append(graph)
            graph_outputs.append(graph_out)
        # Change an input after capture to check that replay computes fresh values.
        args[0].add_(0.25)
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize()
        fresh = tail(*args)
        replay_close = all(torch.allclose(a, b, rtol=1e-5, atol=1e-5)
                           for output in graph_outputs for a, b in zip(fresh, output))
        timings = [[], []]
        for round_index in range(7):
            for idx in ((0, 1) if round_index % 2 == 0 else (1, 0)):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100):
                    graphs[idx].replay()
                end.record()
                end.synchronize()
                timings[idx].append(start.elapsed_time(end) * 1000 / 100)
        traces = []
        for label, fn in (('eager', tail), ('compiled', compiled)):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                fn(*args)
                torch.cuda.synchronize()
            trace = out / f'{label}-b{batch}.json'
            p.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())['traceEvents']
            kernels = [e.get('name') for e in events if e.get('cat') == 'kernel']
            traces.append({'trace': trace.name, 'kernel_count': len(kernels), 'kernels': kernels})
        medians = [statistics.median(v) for v in timings]
        saved = medians[0] - medians[1]
        result['cases'].append({'batch': batch, 'max_abs_h_and_norm': diffs,
                                'allclose': close, 'replay_allclose': replay_close,
                                'samples_us': timings, 'median_us': medians,
                                'saved_us': saved, 'saving_pct': 100 * saved / medians[0],
                                'estimated_us_per_decode_26_boundaries': 26 * saved,
                                'profiles': traces})
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    print('Manual review required: traces and output-code log for fusion, intermediate storage and layout conversions.', flush=True)


if __name__ == '__main__':
    main()
