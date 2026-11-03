"""Load 3 full generation with a bounded mid-decode HIP timeline."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
out = None


def save(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=str) + '\n')


class Window:
    def __init__(self, graph, profiler, first=33, steps=10, synchronize=None, phase=None):
        self.graph, self.profiler, self.count = graph, profiler, 0
        self.first, self.steps = first, steps
        self.started = False
        self.stopped = False
        self.synchronize = synchronize
        self.phase = phase

    def boundary(self, phase):
        if self.phase is not None:
            self.phase(phase, self.count)

    def replay(self):
        self.count += 1
        if self.count == self.first:
            if self.synchronize is not None:
                self.boundary('drain_before_profile')
                self.synchronize()
            self.boundary('profiler_start')
            self.profiler.start()
            self.started = True
            self.boundary('replay_window')
        self.graph.replay()
        if self.count == self.first + self.steps - 1:
            if self.synchronize is not None:
                self.boundary('drain_after_profile_replays')
                self.synchronize()
            self.boundary('profiler_stop')
            self.profiler.stop()
            self.stopped = True
            self.boundary('profiler_stopped')


def main():
    import public_test
    public_test.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    from mlp_native.runtime import load_native

    seed(torch)
    env = environment(torch)
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    save('environment.json', env)
    case_path = ROOT / 'public_test_data/public_cases.json'
    case = json.loads(case_path.read_text())['loads'][2]
    if (case['batch_size'], case['prefix_tokens'], case['new_tokens']) != (4, 32, 512):
        raise ValueError('Unexpected Load 3')
    solution = public_test.load_solution(ROOT / 'submission', ROOT / 'progen2/checkpoints/progen2-medium',
                                         ROOT / 'progen2/tokenizer.json', 'cuda:0')
    native = Path(load_native().library()).resolve()
    save('runtime.json', {'entry': 'submission', 'case_sha256': hashlib.sha256(case_path.read_bytes()).hexdigest(),
                          'native_path': str(native), 'native_sha256': hashlib.sha256(native.read_bytes()).hexdigest(),
                          'metadata': solution.metadata})
    def run(prefixes):
        result = solution.generate(prefixes, case['new_tokens'])
        torch.cuda.synchronize()
        return result

    print('Warmup full Load 3', flush=True)
    run(case['warmup_prefixes'])
    if solution._key != (4, 544) or solution._graph is None:
        raise ValueError('Expected captured capacity 544')
    captures = solution._capture_count
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = run(case['prefixes'])
    elapsed = time.perf_counter() - start
    if output != case['reference_outputs'] or solution._capture_count != captures:
        raise ValueError('Full unprofiled output mismatch or new capture')
    save('unprofiled.json', {'seconds': elapsed, 'tokens_match': True, 'batch': 4,
                              'prefix_tokens': 32, 'new_tokens': 512, 'capacity': 544,
                              'replay_calls': solution._last_replays, 'capture_count': captures})
    print('Collecting replay calls 33 through 42', flush=True)
    profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA])
    original = solution._graph
    window = Window(original, profiler)
    solution._graph = window
    try:
        result = run(case['prefixes'])
    finally:
        solution._graph = original
        if window.started and not window.stopped:
            profiler.stop()
    if not window.stopped or window.count != 511 or result != case['reference_outputs']:
        raise ValueError('Profiled generation, window, replay count or tokens failed')
    profiler.export_chrome_trace(str(out / 'timeline.trace.json'))
    save('result.json', {'decision': 'PENDING_EVIDENCE', 'reason': 'Offline review of HIP API and device correlation required',
                         'window_replay_calls': [33, 42], 'profiled_replay_calls': window.count,
                         'tokens_match': True, 'capacity': 544,
                         'note': 'Profiler start/stop boundaries disturb timing; exclude edge calls. No extrapolation or causal claim is automatic.'})
    print('PENDING_EVIDENCE: review timeline and correlate graph launches with device activities', flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        base = subprocess.check_output(['git', 'rev-parse', f'{BASE}^{{commit}}'], cwd=ROOT, text=True).strip()
        subprocess.run(['git', 'merge-base', '--is-ancestor', base, head], cwd=ROOT, check=True)
        status = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
        changed = subprocess.check_output(['git', 'diff', '--name-only', BASE, 'HEAD'], cwd=ROOT, text=True).splitlines()
        allowed = {'reports/graph-replay-granularity/REVIEW.md', 'tools/graph_replay_gate0.py', 'tools/run_graph_replay_gate0.sh'}
        if set(changed) - allowed or subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True):
            raise ValueError('Unexpected tracked changes from the fixed base')
        save('identity.json', {'head': head, 'base': base, 'git_status': status,
                               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               'changed_paths': changed, 'argv': sys.argv})
        main()
    except BaseException as exc:
        save('failure.json', {'error': str(exc), 'traceback': traceback.format_exc(), 'decision': 'PENDING_EVIDENCE'})
        raise
