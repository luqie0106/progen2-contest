"""Reuse the accepted Graph/token/benchmark worker without changing its timers."""
import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=('joined', 'attention', 'combined'), required=True)
parser.add_argument('--side', choices=('A', 'B'), required=True)
parser.add_argument('--mode', choices=('tokens', 'bench'), required=True)
parser.add_argument('--out', type=Path, required=True)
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
        if args.variant in ('attention', 'combined'):
            allocate = solution._allocate
            def checked_allocate(batch, capacity):
                allocate(batch, capacity)
                active = getattr(solution._attention_fn, '__self__', None) is solution and solution._attention_fn.__name__ == 'fused_attention'
                if active != ((batch, capacity) == (8, 288)):
                    raise ValueError('Effective-length attention dispatch mismatch')
            solution._allocate = checked_allocate
    return solution


contest.load_solution = load
sys.argv = ['worker.py', '--out', str(args.out), '--entry', 'integration', '--mode', args.mode]
runpy.run_path(str(ROOT/'long_kv_attention/worker.py'), run_name='__main__')
