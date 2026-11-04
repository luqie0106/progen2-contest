"""Profile eight actual graph replays within one complete public request."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write


class Observer:
    def __init__(self, graph, torch, out, start=64, steps=8):
        self.graph, self.torch, self.out = graph, torch, out
        self.start, self.steps, self.calls = start, steps, 0
        self.prof = None

    def replay(self):
        i = self.calls
        self.calls += 1
        if i == self.start:
            self.torch.cuda.synchronize()
            self.prof = self.torch.profiler.profile(activities=[
                self.torch.profiler.ProfilerActivity.CPU,
                self.torch.profiler.ProfilerActivity.CUDA])
            self.prof.start()
        self.graph.replay()
        if i == self.start + self.steps - 1:
            self.torch.cuda.synchronize()
            self.prof.stop()
            self.prof.export_chrome_trace(str(self.out / 'decode.trace.json'))


def run(out, load):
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

    out.mkdir(parents=True, exist_ok=False)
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
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != prerequisite['runtime_identity']['extension_sha256']:
        raise ValueError('Native extension differs from accepted binary')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native
    solution = Solution(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    case = next(c for c in cases if c['id'] == load)
    with torch.inference_mode():
        solution.generate(case['warmup_prefixes'], case['new_tokens'])
        if not solution._graph or not solution._fc_out_enabled:
            raise ValueError('Expected target Graph and Load2/3 routes')
        if solution._joined_projection.__func__ is not Joined._joined_projection:
            raise ValueError('Unexpected joined projection')
        if any(p['fc_out'] is not solution._fixed_fc_out[i] for i, p in enumerate(solution._joined_parts)):
            raise ValueError('Unexpected fc_out bindings')
        batch = len(case['prefixes'])
        expected_attention = 'fused_attention' if batch == 8 else '_long_attention'
        if getattr(solution._attention_fn, '__name__', '') != expected_attention:
            raise ValueError('Unexpected attention binding')
        compiled = solution._fixed_fc_out[0].compiled
        kernels = {name: metadata(k, out, batch, name)
                   for name, k in zip(('partial', 'finish'), compiled)}
        write(out / 'kernels.json', kernels)
        for name, digest in prerequisite['candidate_kernels'][str(batch)].items():
            if kernels[name].get('hsaco', {}).get('sha256') != digest:
                raise ValueError('Split-K4 binary differs from accepted artifact: ' + name)
        write(out / 'identity.json', identity(solution, torch))
        graph = solution._graph
        observer = Observer(graph, torch, out)
        solution._graph = observer
        try:
            outputs = solution.generate(case['prefixes'], case['new_tokens'])
        finally:
            solution._graph = graph
        write(out / 'outputs.json', outputs)
        if outputs != case['reference_outputs']:
            raise ValueError('Full public outputs differ')
        if observer.calls != case['new_tokens'] - 1 or not (out / 'decode.trace.json').is_file():
            raise ValueError('Graph window not fully observed')
        from full_step_graph_common import check_progress
        diagnostics = solution.diagnostics()
        check_progress(diagnostics, 'C', batch, case['prefix_tokens'], case['new_tokens'])
        write(out / 'result.json', dict(load=load, status='completed', outputs_match=True,
              replay_count=observer.calls, replay_start=observer.start, replays_profiled=observer.steps,
              attention=expected_attention, joined='F168', fc_out='split-K4', native_path=str(path),
              native_extension_sha256=actual, diagnostics=diagnostics,
              limitation='Profiled graph activities may be incomplete; cumulative durations are not wall time.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--load', required=True)
    args = parser.parse_args()
    run(args.out, args.load)
