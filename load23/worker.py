"""Reuse the accepted Graph/token/benchmark worker without changing its timers."""
import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=('joined', 'attention', 'combined', 'scoped'), required=True)
parser.add_argument('--side', choices=('A', 'B'), required=True)
parser.add_argument('--mode', choices=('tokens', 'bench'), required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--engineering', action='store_true')
args = parser.parse_args()
import public_test as contest
original_load = contest.load_solution


def load(submission, *a, **kw):
    package = 'long_kv_attention' if args.side == 'A' else 'load23_'+args.variant
    solution = original_load(ROOT/package, *a, **kw)
    if args.side == 'B':
        if solution.metadata['load23_variant'] != args.variant:
            raise ValueError('Candidate not installed')
        if args.variant in ('joined', 'combined'):
            from load23_joined.solution import Solution
            # public_test imports a separate module/class; compare source identity.
            import inspect
            if Path(inspect.getsourcefile(solution._joined_projection)).resolve() != Path(inspect.getsourcefile(Solution)).resolve():
                raise ValueError('Wrong joined projection method')
        if args.variant in ('attention', 'combined', 'scoped'):
            allocate = solution._allocate
            if args.variant == 'scoped':
                from load23_scoped.config import JOINED_SHAPES
                from load23_joined.solution import Solution as Joined
                from long_kv_attention.solution import Solution as Control
            def checked_allocate(batch, capacity):
                allocate(batch, capacity)
                active = getattr(solution._attention_fn, '__self__', None) is solution and solution._attention_fn.__name__ == 'fused_attention'
                if active != ((batch, capacity) == (8, 288)):
                    raise ValueError('Effective-length attention dispatch mismatch')
                if args.variant == 'scoped':
                    expected = Joined._joined_projection if (batch,capacity) in JOINED_SHAPES else Control._joined_projection
                    if solution._joined_projection.__func__ is not expected:
                        raise ValueError('Scoped projection dispatch mismatch')
            solution._allocate = checked_allocate
        if args.variant == 'scoped':
            capture = solution._capture
            routes = []
            def capture_with_route():
                capture()
                routes.append(dict(shape=list(solution._key), route=solution.metadata['joined_route']))
                (args.out/'scoped-routes.json').write_text(json.dumps(routes,indent=2)+'\n')
            solution._capture = capture_with_route
    if args.engineering:
        holder['solution'] = solution
    return solution


holder = {}
contest.load_solution = load
sys.argv = ['worker.py', '--out', str(args.out), '--entry', 'integration', '--mode', args.mode]
runpy.run_path(str(ROOT/'long_kv_attention/worker.py'), run_name='__main__')
if args.engineering:
    # Worker has finished all timed generations. Do not reset peak statistics or
    # modify the benchmark timer. These are process-lifetime allocator peaks.
    import statistics
    import time
    import torch
    solution = holder['solution']
    memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  allocated_bytes=torch.cuda.memory_allocated(),
                  reserved_bytes=torch.cuda.memory_reserved(),
                  scope='process lifetime, including initialization/compilation/capture')
    shape = solution._key
    pointers = [t.data_ptr() for t in (*solution._keys,*solution._values)]
    observations = []
    for _ in range(21):
        start = time.perf_counter_ns()
        for _ in range(1000): solution._allocate(*shape)
        observations.append((time.perf_counter_ns()-start)/1000)
    if [t.data_ptr() for t in (*solution._keys,*solution._values)] != pointers:
        raise ValueError('Same-shape engineering probe reallocated KV')
    (args.out/'engineering.json').write_text(json.dumps(dict(memory=memory,
        steady_allocate=dict(shape=list(shape), ns_per_call=observations,
                             median_ns=statistics.median(observations), calls_per_sample=1000,
                             scope='whole warmed _allocate including observers; after all timers; not replay cost')),
        indent=2)+'\n')
