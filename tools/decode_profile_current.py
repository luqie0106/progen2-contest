#!/usr/bin/env python3
"""Observe real generate/replay calls; timing and profiler run in separate processes."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import write


def reuse_native(out):
    """Load the existing premerge extension directly; avoid JIT or shared-cache writes."""
    import importlib.util
    path = Path(os.environ['DECODE_PROFILE_NATIVE_SO']).resolve()
    if path.stem != 'progen_mlp_native_d9b8d6505cff' or not path.is_file():
        raise ValueError('Expected existing frozen native extension .so: '+str(path))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from mlp_native import runtime
    runtime.load_native = lambda: native
    sys.modules[path.stem] = native
    from mlp_native_common import sha
    write(out/'native-reuse.json', dict(path=str(path), sha256=sha(path), loader='existing artifact; no JIT build'))


def category(name, cat='kernel'):
    """Name evidence only, never pretend to recover graph CPU/module correlation."""
    n = name.lower()
    if 'memcpy' in cat.lower() or 'memset' in cat.lower():
        return 'data'
    if any(s in n for s in ('softmax', 'scaled_dot', 'attention', 'masked_fill_kernel', 'logical_not_kernel')):
        return 'attention'
    if any(s in n for s in ('gemm', 'gemv', 'cijk', 'tensile')):
        return 'matrix_compute_unresolved_linear_vs_attention'
    if any(s in n for s in ('layer_norm', 'layernorm', 'gelu', 'add_functor', 'addfunctor', 'mulfunctor', 'cudafunctor_add', 'cudafunctoronself_add')):
        return 'small_ops'
    if any(s in n for s in ('_rope_cache', 'copy_kernel', 'index_copy', 'indexselect', 'index_select', 'catarraybatchedcopy', 'direct_copy')):
        return 'data'
    return 'other_unresolved'


def summarize_trace(path, steps):
    events = json.loads(path.read_text())['traceEvents']
    launches = [e for e in events if e.get('ph') == 'X'
                and e.get('cat') in ('cuda_runtime', 'hip_runtime')
                and e.get('name') == 'hipGraphLaunch']
    correlations = [e.get('args', {}).get('correlation') for e in launches]
    unique_correlations = {c for c in correlations if c is not None and correlations.count(c) == 1}
    excluded_count = 0
    rows = defaultdict(lambda: [0, 0.0])
    intervals = []
    host = defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get('ph') != 'X' or 'dur' not in e:
            continue
        cat, name = e.get('cat', ''), e.get('name', '')
        # Explicit trace activity types only: device annotations are not kernels.
        if cat.lower() in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            if e.get('args', {}).get('correlation') not in unique_correlations:
                excluded_count += 1
                continue
            key = (category(name, cat), name, cat)
            rows[key][0] += 1
            rows[key][1] += e['dur']
            intervals.append((e['ts'], e['ts']+e['dur']))
        elif 'hipgraphlaunch' in name.lower():
            host[name][0] += 1
            host[name][1] += e['dur']
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    with path.with_suffix('.kernels.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['category', 'name', 'activity_type', 'count', 'cumulative_us', 'us_per_step'])
        for (cat, name, kind), (count, us) in sorted(rows.items(), key=lambda x: -x[1][1]):
            w.writerow([cat, name, kind, count, us, us/steps])
    totals = defaultdict(float)
    for (cat, _, _), (_, us) in rows.items():
        totals[cat] += us
    kernel_count = sum(count for (_, _, kind), (count, _) in rows.items() if kind.lower() == 'kernel')
    visibility = ('unavailable_graph_internal_kernels' if not kernel_count else
                  'insufficient_graph_kernel_coverage' if kernel_count < 27*steps else 'observed_partial_semantics')
    return dict(device_status=visibility, kernel_count=kernel_count,
                attribution_policy='device activity correlation -> unique hipGraphLaunch runtime event',
                graph_launch_count=len(launches), excluded_non_graph_or_ambiguous_activities=excluded_count,
                kernel_count_per_step=kernel_count/steps,
                device_activity_count=sum(r[0] for r in rows.values()),
                category_cumulative_us=dict(totals),
                category_us_per_step={k: v/steps for k, v in totals.items()},
                device_interval_union_us=sum(b-a for a, b in merged),
                graph_launch_host_calls=dict(host),
                limitation='Kernel names only; matrix kernels can serve Linear or Attention. No guessed layer/shape attribution. '
                           'No device events means this profiler did not expose graph internals, not one kernel per graph. '
                           'Cumulative device times and profiled wall time are not ordinary inference latency.')


class ReplayObserver:
    def __init__(self, graph, torch, mode, start, steps, out):
        self.graph, self.torch, self.mode = graph, torch, mode
        self.start, self.steps, self.out = start, steps, out
        self.calls = 0
        self.host = []
        self.pairs = []
        self.prof = None
        self.result = {}

    def event(self):
        return self.torch.cuda.Event(enable_timing=True)

    def replay(self):
        t = self.torch
        i = self.calls
        self.calls += 1
        if i == 0:
            self.prefill_end = self.event()
            self.prefill_end.record()
            self.first_replay_wall = time.perf_counter()
        if not self.start <= i < self.start+self.steps:
            return self.graph.replay()
        if i == self.start:
            # Drain prefill and earlier replays before opening the stable window.
            t.cuda.synchronize()
            if self.mode == 'profile':
                self.prof = t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,
                                                          t.profiler.ProfilerActivity.CUDA])
                self.prof.start()
            self.begin, self.end = self.event(), self.event()
            self.wall = time.perf_counter()
            self.begin.record()
        if self.mode == 'single':
            a, b = self.event(), self.event()
            a.record()
        before = time.perf_counter()
        self.graph.replay()
        self.host.append(time.perf_counter()-before)
        if self.mode == 'single':
            b.record()
            self.pairs.append((a, b))
        if i == self.start+self.steps-1:
            self.end.record()
            submitted = time.perf_counter()
            self.end.synchronize()
            complete = time.perf_counter()
            self.result = dict(mode=self.mode, replay_index_zero_based=self.start, steps=self.steps,
                               host_replay_submit_s=self.host,
                               host_replay_submit_total_s=sum(self.host),
                               window_submit_wall_s=submitted-self.wall,
                               completion_wait_s=complete-submitted,
                               synchronized_window_wall_s=complete-self.wall,
                               synchronized_mean_step_ms=1000*(complete-self.wall)/self.steps,
                               host_replay_submit_mean_us=1e6*sum(self.host)/self.steps,
                               device_window_ms=self.begin.elapsed_time(self.end),
                               device_mean_step_ms=self.begin.elapsed_time(self.end)/self.steps,
                               single_step_device_ms=[a.elapsed_time(b) for a, b in self.pairs])
            if self.prof is not None:
                self.prof.stop()
                self.prof.export_chrome_trace(str(self.out/'decode.trace.json'))
                self.result['attribution'] = summarize_trace(self.out/'decode.trace.json', self.steps)
            write(self.out/(self.mode+'.json'), self.result)


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    from cross_module_gemm_worker import runtime, record_model
    torch, contest, env = runtime(args.out)
    reuse_native(args.out)
    from graph_dataflow_fusion.solution import Solution
    solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
    record_model(args.out, solution)
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    case = next(c for c in cases if c['id'] == args.load)
    if args.start+args.steps > case['new_tokens']-1:
        raise ValueError('Window exceeds real decode replay count')
    # Full normal warmup also compiles/captures the exact workload before observation.
    solution.generate(case['warmup_prefixes'], case['new_tokens'])
    graph = solution._graph
    capture_count = solution._capture_count
    if not (graph is not None and solution.decode_mode == 'graph'
            and solution.metadata['merged_qkv_mlp_gemm']):
        raise ValueError('Expected full-step Graph and cross-module GEMM')
    write(args.out/'metadata.json', dict(entry='graph_dataflow_fusion/solution.py',
          load=case, metadata=solution.metadata, profiler=args.mode == 'profile',
          caches={k: os.environ.get(k) for k in ('TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'TMPDIR')},
          method='Full real generate; graph proxy only observes replay; no replacement decode loop. '
                 'Window starts after 64 real replays by default. Events on current stream; explicit sync at window edges. '
                 'Capture and prefill excluded from window. Per-step event run is separate from continuous timing. '
                 'Request-to-first-replay boundary includes reset, input setup, prefill and KV/first-token preparation.'))
    observer = ReplayObserver(graph, torch, args.mode, args.start, args.steps, args.out)
    solution._graph = observer
    torch.cuda.synchronize()
    request_begin = observer.event()
    request_begin.record()
    wall = time.perf_counter()
    try:
        value = solution.generate(case['prefixes'], case['new_tokens'])
        torch.cuda.synchronize()
        request_wall = time.perf_counter()-wall
    finally:
        solution._graph = graph
    from full_step_graph_common import check_progress
    diag = solution.diagnostics()
    if solution._capture_count != capture_count:
        raise ValueError('Recapture in observed generate')
    if not bool(torch.isfinite(solution._last_logits).all()):
        raise ValueError('Nonfinite observed logits')
    check_progress(diag, 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    if value != case['reference_outputs']:
        raise ValueError('Observed generate Token mismatch')
    if not observer.result or observer.calls != case['new_tokens']-1:
        raise ValueError('Incomplete observed real decode window')
    write(args.out/'request.json', dict(exact_match=True, outputs=value, diagnostics=diag,
          total_observed_request_wall_s=request_wall,
          request_to_first_replay_host_s=observer.first_replay_wall-wall,
          request_to_first_replay_device_ms=request_begin.elapsed_time(observer.prefill_end),
          note='Request wall includes observer pauses; use stage 1 Benchmark for full generation latency. '
               'Prefill boundary includes reset/setup/KV preparation; first generated token comes from prefill.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('continuous', 'single', 'profile'), required=True)
    p.add_argument('--load', required=True)
    p.add_argument('--start', type=int, default=64)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.start < 0 or args.steps < 1:
        p.error('Require start >=0 and steps >0')
    main(args)
