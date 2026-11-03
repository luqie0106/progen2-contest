"""Profile short replay windows on complete current-integration generations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n')


def copy_loaded_inductor_wrappers(out):
    generated = out / 'generated'
    generated.mkdir(exist_ok=True)
    try:
        from torch._inductor.codecache import PyCodeCache
        modules = getattr(PyCodeCache, 'cache', {}).values()
    except (ImportError, AttributeError):
        write(out / 'inductor-wrappers.json', {'status': 'cache_api_unavailable', 'files': []})
        return
    files = []
    seen = set()
    for module in modules:
        source = getattr(module, '__file__', None)
        if not source:
            continue
        source = Path(source)
        if source.suffix != '.py' or not source.is_file() or source in seen:
            continue
        seen.add(source)
        target = generated / ('%03d-%s' % (len(files), source.name))
        shutil.copy2(source, target)
        files.append(dict(source=str(source), copy=str(target.relative_to(out))))
    write(out / 'inductor-wrappers.json', {'status': 'copied_loaded_modules', 'files': files})


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def identity(out):
    head = git('rev-parse', 'HEAD')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    changed = git('diff', '--name-only', BASE, head).splitlines()
    if any(not path.startswith(('tools/', 'reports/')) for path in changed):
        raise ValueError('Current integration compute paths differ from the frozen base')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Tracked workspace changes present')
    write(out / 'identity.json', dict(head=head, base=BASE, branch=git('branch', '--show-current'),
                                      changed_paths=changed, status=git('status', '--short')))


def expected_route(case):
    batch = case['batch_size']
    capacity = case['prefix_tokens'] + case['new_tokens']
    if capacity == 288:
        return 'cap288', batch, capacity
    if batch == 4 and capacity in (544, 576):
        return 'long-tile128', batch, capacity
    return 'math', batch, capacity


def verify_route(solution, case):
    route, batch, capacity = expected_route(case)
    if solution._key != (batch, capacity) or solution._graph is None:
        raise ValueError('Expected full-generation Graph capture for the public request')
    metadata_route = solution.metadata.get('long_kv_attention_route')
    expected_metadata = {'cap288': 'cap288', 'long-tile128': 'long-tile128', 'math': 'math'}[route]
    if metadata_route != expected_metadata:
        raise ValueError('Unexpected current attention route metadata')
    attention = getattr(solution._attention_fn, '__name__', None)
    expected_attention = {'cap288': 'fused_attention', 'long-tile128': '_long_attention', 'math': None}[route]
    if attention != expected_attention:
        raise ValueError('Unexpected attention dispatch callable')
    return dict(route=route, batch=batch, capacity=capacity, attention_callable=attention,
                capture_count=solution._capture_count)


class ReplayTiming:
    """Two device events bracket the real decode loop without a profiler."""
    def __init__(self, graph, torch, replays):
        self.graph, self.replays = graph, replays
        self.begin = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.host_us = []
        self.first_host_time = None

    def replay(self):
        if not self.host_us:
            self.first_host_time = time.perf_counter()
            self.begin.record()
        start = time.perf_counter()
        self.graph.replay()
        self.host_us.append((time.perf_counter() - start) * 1e6)
        if len(self.host_us) == self.replays:
            self.end.record()


def diagnostic(solution, torch, case, out):
    name = case['id']
    run_dir = out / name
    run_dir.mkdir(parents=True, exist_ok=False)
    prior_key = solution._key
    prior_captures = solution._capture_count
    print('BEGIN warmup ' + name, flush=True)
    solution.generate(case['warmup_prefixes'], case['new_tokens'])
    torch.cuda.synchronize()
    warmed = verify_route(solution, case)
    expected_captures = prior_captures + (prior_key != solution._key)
    if warmed['capture_count'] != expected_captures:
        raise ValueError('Warmup caused an unexpected graph capture count')
    route = warmed
    capture_count = solution._capture_count

    print('BEGIN unprofiled ' + name, flush=True)
    graph = solution._graph
    timing = ReplayTiming(graph, torch, case['new_tokens'] - 1)
    solution._graph = timing
    request_begin = torch.cuda.Event(enable_timing=True)
    request_begin.record()
    start = time.perf_counter()
    try:
        outputs = solution.generate(case['prefixes'], case['new_tokens'])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        solution._graph = graph
    if outputs != case['reference_outputs']:
        raise ValueError('Unprofiled complete-generation Token mismatch')
    if solution._capture_count != capture_count:
        raise ValueError('Unprofiled generation caused graph recapture')
    from full_step_graph_common import check_progress
    check_progress(solution.diagnostics(), 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    write(run_dir / 'unprofiled.json', dict(seconds=elapsed, tokens_match=True, route=route,
         output=outputs, diagnostics=solution.diagnostics(), replays=solution._last_replays,
         decode_device_span_ms=timing.begin.elapsed_time(timing.end),
         request_setup_device_span_ms=request_begin.elapsed_time(timing.begin),
         request_to_first_replay_wall_s=timing.first_host_time - start,
         host_submit_us_per_replay=timing.host_us,
         timing_scope='One diagnostic generation with a replay observer and boundary device events. '
                      'Setup includes reset, real prefill and first-token/KV preparation. '
                      'Device span includes scheduling gaps. Host submission overlaps device work.'))

    replay_count = case['new_tokens'] - 1
    starts = sorted(set((1, max(1, replay_count // 2), max(1, replay_count - 7))))
    windows = []
    for first in starts:
        profile_dir = run_dir / ('replay-%04d-%04d' % (first, first + 7))
        profile_dir.mkdir()
        profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA])
        from graph_replay_gate0 import Window
        graph = solution._graph
        def phase(label, replay):
            print('PHASE', name, first, label, replay, flush=True)
            write(profile_dir / 'progress.json', dict(phase=label, replay=replay,
                                                       first_replay=first, last_replay=first + 7))
        observer = Window(graph, profiler, first=first, steps=8,
                          synchronize=torch.cuda.synchronize, phase=phase)
        solution._graph = observer
        print('BEGIN profile ' + name + ' replay ' + str(first), flush=True)
        try:
            profiled_outputs = solution.generate(case['prefixes'], case['new_tokens'])
            torch.cuda.synchronize()
        finally:
            solution._graph = graph
            if observer.started and not observer.stopped:
                profiler.stop()
        if (not observer.stopped or observer.count != replay_count
                or profiled_outputs != case['reference_outputs']):
            raise ValueError('Profile window, replay count, or complete tokens failed')
        if solution._capture_count != capture_count:
            raise ValueError('Profiled generation caused graph recapture')
        trace = profile_dir / 'timeline.trace.json'
        phase('trace_export', observer.count)
        profiler.export_chrome_trace(str(trace))
        windows.append(dict(first_replay=first, last_replay=first + 7,
                            trace=str(trace.relative_to(out)), tokens_match=True,
                            replay_count=observer.count))
        write(run_dir / 'windows.json', windows)
        phase('complete', observer.count)
        print('PROFILED', name, first, first + 7, flush=True)

    from current_fp32_kernel_map import collect
    print('BEGIN kernel-map ' + name, flush=True)
    collect(solution, run_dir / 'kernel-map')
    write(run_dir / 'result.json', dict(load=name, full_generation_seconds=elapsed,
         full_token_match=True, route=route, windows=windows,
         profile_boundary='Device synchronized immediately before profiler start and before profiler stop. '
                          'The observed queue-drained windows do not reproduce normal replay queue depth.',
         limitation='Replay-window traces are profiled diagnostics. Cumulative device duration is not generation latency.'
         ))
    print('COMPLETE', name, elapsed, flush=True)


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    identity(args.out)
    import public_test
    public_test.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    from mlp_native.runtime import load_native
    import torch.cuda.tunable as tunable
    import triton

    seed(torch)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('Real HIP/DCU runtime is required')
    props = torch.cuda.get_device_properties(0)
    if not str(getattr(props, 'gcnArchName', '')).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    if tunable.is_enabled() or tunable.tuning_is_enabled():
        raise ValueError('TunableOp must be disabled')

    case_data = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())
    cases = [case for case in case_data['loads'] if not args.load or case['id'] in args.load]
    if len(cases) != (len(args.load) if args.load else 4):
        raise ValueError('Unknown or duplicate load selection')
    if args.load and len(set(args.load)) != len(args.load):
        raise ValueError('Duplicate load selection')

    solution = public_test.load_solution(ROOT / 'submission', ROOT / 'progen2/checkpoints/progen2-medium',
                                         ROOT / 'progen2/tokenizer.json', 'cuda:0')
    native = load_native()
    native_library = Path(native.library()).resolve()
    env = environment(torch)
    require_runtime(torch, env)
    from bench_joined_gemm_inductor import compile_options
    options, supported_options = compile_options()
    block = solution.blocks[0]
    def tensor_layout(tensor):
        return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype))
    runtime = dict(environment=env, entry='submission/solution.py', metadata=solution.metadata,
                   native_extension_path=str(Path(native.__file__).resolve()),
                   native_extension_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                   native_library_path=str(native_library),
                   native_library_sha256=hashlib.sha256(native_library.read_bytes()).hexdigest(),
                   triton=triton.__version__,
                   device_properties=dict(name=props.name,
                       architecture=getattr(props, 'gcnArchName', None),
                       compute_units=getattr(props, 'multi_processor_count', None)),
                   joined_inductor_options=options, supported_inductor_config=supported_options,
                   layouts=dict(joined_weight=tensor_layout(solution._joined_weights[0]),
                                qkv_weight=tensor_layout(block.attn.qkv_proj.weight),
                                out_projection_weight=tensor_layout(block.attn.out_proj.weight),
                                fc_in_weight=tensor_layout(block.mlp.fc_in.weight),
                                fc_out_weight=tensor_layout(block.mlp.fc_out.weight)))
    write(args.out / 'runtime.json', runtime)
    write(args.out / 'cases.json', cases)
    for case in cases:
        diagnostic(solution, torch, case, args.out)
    copy_loaded_inductor_wrappers(args.out)
    print('COMPLETE all selected loads', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--load', action='append', help='Public load ID, repeatable. Default all four.')
    args = parser.parse_args()
    had_output = args.out.exists()
    try:
        main(args)
    except BaseException as exc:
        if not had_output:
            args.out.mkdir(parents=True, exist_ok=True)
            write(args.out / 'failure.json', dict(error=str(exc), traceback=traceback.format_exc()))
        raise
