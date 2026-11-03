"""Reuse the existing full-Graph worker with this experiment's two entries."""
import argparse
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT)]
import full_step_graph_worker as worker
from mlp_native_common import sha, write
import mlp_native.runtime as native_runtime
from compiled_decode_tail.compat import installed_metadata

# Both entries inherit the same installed pre-Graph combination. The old
# worker's side A was a pre-Graph entry, unlike this experiment's control.
worker.installed_metadata = installed_metadata

original_load_native = native_runtime.load_native
def observed_native():
    native = original_load_native()
    write(a.out / 'native-extension.json', {'path': native.__file__, 'sha256': sha(native.__file__)})
    return native
native_runtime.load_native = observed_native

worker.ENTRIES.clear()
worker.ENTRIES.update(A='cross_module_gemm', C='compiled_decode_tail')

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--side', choices=('A', 'C'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
a = p.parse_args()
a.out.mkdir(exist_ok=False)
import public_test as contest
from full_step_graph_common import check_progress

original_load = contest.load_solution
original_validate = contest.validate_outputs
holder, progression = {}, []
def load_observed(*args, **kwargs):
    solution = original_load(*args, **kwargs)
    holder['solution'] = solution
    return solution
def validate_observed(value, batch, tokens):
    value = original_validate(value, batch, tokens)
    solution = holder.get('solution')
    if solution is not None and solution._request is not None:
        diag = solution.diagnostics()
        request = diag['request']
        check_progress(diag, 'C', request['batch'], request['prefix'], request['generated'])
        progression.append(diag)
        write(a.out / 'observed-progression.json', progression)
    return value
contest.load_solution = load_observed
contest.validate_outputs = validate_observed
try:
    worker.run(a.out, a.side, a.mode)
except Exception as exc:
    write(a.out / 'failure.json', {'error': str(exc), 'traceback': traceback.format_exc()})
    traceback.print_exc()
    sys.exit(1)
