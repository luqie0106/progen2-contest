"""Reuse full Graph worker and observe both paths only while capturing."""
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT)]
import full_step_graph_worker as worker
import public_test as contest

original_run = worker.run
def combined_run(out, side, mode):
    worker.ENTRIES['C'] = 'graph_dataflow_compiled_tail'
    return original_run(out, side, mode)
worker.run = combined_run

original_load = contest.load_solution
def load_observed(*args, **kwargs):
    solution = original_load(*args, **kwargs)
    if not hasattr(solution, '_rope_cache'):
        return solution
    capture = solution._capture
    rows = []
    def observed_capture():
        direct, compiled = solution._rope_cache, solution._compiled_tail
        counts = {'rope_cache': 0, 'compiled_tail': 0}
        def count_rope(*a, **kw):
            counts['rope_cache'] += 1
            return direct(*a, **kw)
        def count_tail(*a, **kw):
            counts['compiled_tail'] += 1
            return compiled(*a, **kw)
        solution._rope_cache, solution._compiled_tail = count_rope, count_tail
        try:
            capture()
        finally:
            solution._rope_cache, solution._compiled_tail = direct, compiled
        row = {'batch': solution._key[0], 'capacity': solution._key[1], **counts}
        rows.append(row)
        out = Path(sys.argv[sys.argv.index('--out')+1])
        (out/'capture-paths.json').write_text(json.dumps(rows, indent=2)+'\n')
        if counts != {'rope_cache': 108, 'compiled_tail': 104}:
            raise ValueError('Expected both paths across 3 warmups and 1 capture')
    solution._capture = observed_capture
    return solution
contest.load_solution = load_observed
runpy.run_path(str(ROOT/'compiled_decode_tail/worker.py'), run_name='__main__')
