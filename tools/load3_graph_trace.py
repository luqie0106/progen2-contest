"""Collect eight real decode replays inside the full B4/L32/G512 request."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path

from profile_inference import count_launch_apis, write_device_events, write_events
from timeline_report import DEVICE_CATEGORIES, interval, window_metrics

LABEL = 'load3.graph.replays_256_to_263'
FIRST = 256
COUNT = 8


def summarize_trace(trace):
    events = [row for row in trace['traceEvents']
              if row.get('ph') == 'X' and 'ts' in row and 'dur' in row]
    roots = [row for row in events if row.get('cat') == 'user_annotation' and row['name'] == LABEL]
    if len(roots) != 1:
        raise ValueError('Expected one explicit Load3 replay scope')
    window = interval(roots[0])
    devices = [row for row in events if row.get('cat') in DEVICE_CATEGORIES
               and row['ts'] < window[1] and interval(row)[1] > window[0]]
    device_ids = {row.get('args', {}).get('device') for row in devices}
    if len(device_ids) != 1 or None in device_ids:
        raise ValueError('Expected activities on one explicit DCU')
    groups = defaultdict(lambda: [0, 0.0])
    for row in devices:
        if row['cat'] != 'kernel':
            continue
        start, end = interval(row)
        calls = groups[row['name']]
        calls[0] += 1
        calls[1] += min(end, window[1]) - max(start, window[0])
    if not groups:
        raise ValueError('No kernel activity observed during Graph replay')
    metrics = window_metrics(devices, window)
    rows = [dict(kernel=name, calls=calls, duration_us=duration,
                 us_per_replay=duration / COUNT, pct=100 * duration / metrics['kernel_duration_sum_us'])
            for name, (calls, duration) in groups.items()]
    rows.sort(key=lambda row: (-row['duration_us'], row['kernel']))
    return dict(first_replay=FIRST, replay_count=COUNT, device=next(iter(device_ids)),
                timeline=metrics, kernels=rows)


def profile(model, case, torch, out, root):
    from fc_out_splitk4.probe import metadata
    from full_step_graph_common import check_progress
    from mlp_native_common import write

    batch, length, count = (case[key] for key in ('batch_size', 'prefix_tokens', 'new_tokens'))
    assert (batch, length, count) == (4, 32, 512)
    graph = model._graph
    captures = model._capture_count
    assert graph is not None and model._key == (4, 544) and model._fc_out_enabled
    assert model.metadata['joined_route'] == 'F168'
    assert model.metadata['long_kv_attention_route'] == 'long-tile128'
    pre = json.loads((root / 'fc_out_full/prerequisite.json').read_text())
    kernels = {role: metadata(binary, out, batch, role)
               for role, binary in zip(('partial', 'finish'), model._fixed_fc_out[0].compiled)}
    write(out / 'candidate-kernels.json', kernels)
    for role, digest in pre['candidate_kernels']['4'].items():
        assert kernels[role]['hsaco']['sha256'] == digest

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    scope = ExitStack()
    profiler = None

    class WindowGraph:
        calls = 0

        def __init__(self, traced):
            self.traced = traced

        def replay(self):
            nonlocal profiler
            self.calls += 1
            if self.calls == FIRST:
                if self.traced:
                    torch.cuda.synchronize(model.device)
                    print('BEGIN Load3 eight-replay trace', flush=True)
                    profiler = scope.enter_context(torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]))
                    scope.enter_context(torch.profiler.record_function(LABEL))
                else:
                    start.record()
            graph.replay()
            if self.calls == FIRST + COUNT - 1:
                if self.traced:
                    torch.cuda.synchronize(model.device)
                    scope.close()
                    print('END Load3 eight-replay trace', flush=True)
                else:
                    end.record()

    progress = {}
    for traced in (False, True):
        model.reset()
        wrapper = WindowGraph(traced)
        model._graph = wrapper
        try:
            output = model.generate(case['prefixes'], count)
            assert model._graph is wrapper and wrapper.calls == count - 1
        finally:
            model._graph = graph
            scope.close()
        assert output == case['reference_outputs']
        diag = model.diagnostics()
        check_progress(diag, 'C', batch, length, count)
        assert diag['capture_count'] == captures
        progress['profiled' if traced else 'event_only'] = diag
    assert progress['profiled']['kv_pointers'] == progress['event_only']['kv_pointers']
    window_ms = start.elapsed_time(end)
    assert window_ms > 0
    write(out / 'replay-progress.json', progress)
    averages = profiler.key_averages()
    write_events(out / 'load3-ops.csv', averages)
    write_device_events(out / 'load3-device.csv', profiler.events(), (LABEL,))
    trace = out / 'load3.trace.json'
    profiler.export_chrome_trace(str(trace))
    summary = summarize_trace(json.loads(trace.read_text()))
    with (out / 'load3-kernels.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary['kernels'][0]))
        writer.writeheader()
        writer.writerows(summary['kernels'])
    write(out / 'load3-kernel-summary.json', summary)
    return dict(event_only_window_ms=window_ms, event_only_ms_per_replay=window_ms / COUNT,
                graph_launches=count_launch_apis(averages), kernel_summary=summary, exact=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', type=Path, required=True)
    path = parser.parse_args().review
    expected = json.loads((path / 'load3-kernel-summary.json').read_text())
    if summarize_trace(json.loads((path / 'load3.trace.json').read_text())) != expected:
        raise ValueError('Saved summary differs from raw trace')
    print('LOAD3_TRACE_OFFLINE_CHECK_PASS')
