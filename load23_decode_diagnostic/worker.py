"""Profile eight actual graph replays within one complete public request."""
import argparse
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write
from profile_evidence import COUNT, FIRST, LABEL


class Observer:
    def __init__(self, graph, torch, scope, traced):
        self.graph, self.torch, self.scope, self.traced = graph, torch, scope, traced
        self.calls = 0
        self.prof = None
        if not traced:
            self.begin = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)

    def replay(self):
        i = self.calls
        self.calls += 1
        if i == FIRST:
            if self.traced:
                self.torch.cuda.synchronize()
                self.prof = self.scope.enter_context(self.torch.profiler.profile(activities=[
                    self.torch.profiler.ProfilerActivity.CPU,
                    self.torch.profiler.ProfilerActivity.CUDA]))
                self.scope.enter_context(self.torch.profiler.record_function(LABEL))
            else:
                self.begin.record()
        self.graph.replay()
        if i == FIRST + COUNT - 1:
            if self.traced:
                self.torch.cuda.synchronize()
                self.scope.close()
            else:
                self.end.record()


def observe(solution, torch, out, case, traced):
    from full_step_graph_common import check_progress

    tag = 'profiled' if traced else 'event-only'
    print('BEGIN', tag, flush=True)
    graph = solution._graph
    captures = solution._capture_count
    solution.reset()
    scope = ExitStack()
    observer = Observer(graph, torch, scope, traced)
    try:
        with scope:
            solution._graph = observer
            outputs = solution.generate(case['prefixes'], case['new_tokens'])
            reused = solution._graph is observer
    finally:
        solution._graph = graph
        if traced and observer.prof is not None:
            observer.prof.export_chrome_trace(str(out / 'decode.trace.json'))
    write(out / ('outputs.json' if traced else 'event-only-outputs.json'), outputs)
    diagnostics = solution.diagnostics()
    write(out / (tag + '-progress.json'), diagnostics)
    check_progress(diagnostics, 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    if outputs != case['reference_outputs']:
        raise ValueError('Full public outputs differ: ' + tag)
    if not reused or diagnostics['capture_count'] != captures or observer.calls != case['new_tokens'] - 1:
        raise ValueError('Expected reuse of the warmed single-step Graph: ' + tag)
    print('END', tag, flush=True)
    return diagnostics, None if traced else observer.begin.elapsed_time(observer.end)


def run(out, load, probe=None):
    out.mkdir(parents=True, exist_ok=False)
    import public_test as contest
    from cap288_effective_length.runtime import install_run_cache
    os.environ['CAP288_EFFECTIVE_RUN'] = str(out.parent)
    install_run_cache()
    contest.configure_runtime()
    # Keep new compiler caches in this run's results, outside the shared cache.
    for key, name in (('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                      ('TORCH_EXTENSIONS_DIR', 'extensions'), ('TMPDIR', 'tmp')):
        directory = out.parent / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    from mlp_native import runtime as native_runtime
    from load23_joined.solution import Solution as Joined
    from fc_out_splitk4.probe import metadata
    from linear_budget.runtime import identity
    from submission.solution import Solution

    from mlp_native_common import sha
    seed(torch)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = environment(torch)
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    path = Path(os.environ['PROGEN_MLP_NATIVE_SO']).resolve()
    prerequisite = json.loads((ROOT / 'fc_out_full/prerequisite.json').read_text())
    actual = sha(path)
    write(out / 'extension-pin.json', dict(path=str(path), sha256=actual))
    if actual != prerequisite['runtime_identity']['extension_sha256']:
        raise ValueError('Native extension differs from accepted binary')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native
    solution = Solution(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    case = next(c for c in cases if c['id'] == load)
    batch, length, count = (case[k] for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
    with torch.inference_mode():
        print('BEGIN warmup', load, flush=True)
        solution.generate(case['warmup_prefixes'], count)
        if (solution._graph is None or solution._key != (batch, length + count)
                or solution._last_route != 'single-graph' or not solution._fc_out_enabled):
            raise ValueError('Expected target Graph and Load2/3 routes')
        if solution._joined_projection.__func__ is not Joined._joined_projection:
            raise ValueError('Unexpected joined projection')
        if len(solution._joined_parts) != 27 or any(
                p['fc_out'] is not solution._fixed_fc_out[i] for i, p in enumerate(solution._joined_parts)):
            raise ValueError('Unexpected fc_out bindings')
        from load23_attention.solution import Solution as Load2Attention
        from cap288_effective_length.solution import Solution as Cap288Attention
        from long_kv_attention.solution import Solution as LongAttention
        attention_functions = ((Load2Attention.fused_attention, Cap288Attention.fused_attention)
                               if batch == 8 else (LongAttention._long_attention,))
        attention = getattr(solution._attention_fn, '__func__', None)
        if attention not in attention_functions or solution._step.__func__ is not solution._fused_step.__func__:
            raise ValueError('Unexpected attention binding')
        runtime = identity(solution, torch)
        runtime.update(native_extension_path=str(Path(native.__file__).resolve()),
                       parameters_fp32=all(p.dtype == torch.float32 for p in solution.model.parameters()),
                       attention_binding=attention.__module__ + '.' + attention.__qualname__)
        write(out / 'identity.json', runtime)
        accepted = prerequisite['runtime_identity']
        if any(runtime[k] != accepted[k] for k in ('runtime', 'environment', 'extension_sha256')):
            raise ValueError('Actual runtime/model/native identity differs from accepted environment')
        if Path(runtime['native_extension_path']) != path or not runtime['parameters_fp32']:
            raise ValueError('Expected pinned native path and FP32 parameters')
        compiled = solution._fixed_fc_out[0].compiled
        kernels = {name: metadata(k, out, batch, name)
                   for name, k in zip(('partial', 'finish'), compiled)}
        write(out / 'kernels.json', kernels)
        for name, digest in prerequisite['candidate_kernels'][str(batch)].items():
            if kernels[name].get('hsaco', {}).get('sha256') != digest:
                raise ValueError('Split-K4 binary differs from accepted artifact: ' + name)
        if probe:
            from layout_probe import measure
            measure(solution, case, torch, out, probe)
            return
        timed, window_ms = observe(solution, torch, out, case, traced=False)
        write(out / 'event-only-window.json', dict(replay_start=FIRST, replays=COUNT, elapsed_ms=window_ms))
        profiled, _ = observe(solution, torch, out, case, traced=True)
        if timed['kv_pointers'] != profiled['kv_pointers']:
            raise ValueError('KV storages changed between full requests')
        write(out / 'result.json', dict(load=load, status='completed', outputs_match=True,
              shape=[batch, length, count], replay_count=profiled['replay_calls'], replay_start=FIRST,
              replays_profiled=COUNT, event_only_window_ms=window_ms, native_path=str(path),
              attention='effective-length-tile128', joined='F168', fc_out='split-K4',
              native_extension_sha256=actual))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--load', required=True)
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument('--joined-layout', dest='probe', action='store_const', const='joined-layout')
    probes.add_argument('--fcout-n32', dest='probe', action='store_const', const='fcout-n32')
    args = parser.parse_args()
    run(args.out, args.load, args.probe)
