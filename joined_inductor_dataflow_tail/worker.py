"""Run the existing full Graph validation worker for one integrated entry."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT)]
import full_step_graph_worker as worker
from compiled_decode_tail.compat import installed_metadata
from mlp_native_common import sha, write
import mlp_native.runtime as native_runtime
import public_test as contest

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--entry', choices=('A', 'B'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
a = p.parse_args()
a.out.mkdir(exist_ok=False)
worker.ENTRIES['C'] = 'graph_dataflow_compiled_tail' if a.entry == 'A' else 'joined_inductor_dataflow_tail'
worker.installed_metadata = installed_metadata
native_load = native_runtime.load_native

def observed_native():
    native = native_load()
    write(a.out / 'native-extension.json', {'path': native.__file__, 'sha256': sha(native.__file__)})
    return native
native_runtime.load_native = observed_native
original_load = contest.load_solution
original_validate = contest.validate_outputs
holder = {}

def observed_validate(value, batch, count):
    value = original_validate(value, batch, count)
    solution = holder.get('solution')
    if solution is not None and solution._request is not None:
        import torch
        if not bool(torch.isfinite(solution._last_logits).all()):
            raise ValueError('Nonfinite final logits')
    return value
contest.validate_outputs = observed_validate

def observed_load(*args, **kwargs):
    solution = original_load(*args, **kwargs)
    holder['solution'] = solution
    capture = solution._capture
    rows = []
    def observed_capture():
        names = ('_joined_projection', '_rope_cache', '_compiled_tail')
        originals = {name: getattr(solution, name) for name in names}
        counts = {name: 0 for name in names}
        def wrap(name):
            def call(*args, **kwargs):
                counts[name] += 1
                return originals[name](*args, **kwargs)
            return call
        for name in names:
            setattr(solution, name, wrap(name))
        try:
            capture()
        finally:
            for name, value in originals.items():
                setattr(solution, name, value)
        rows.append({'key': list(solution._key), 'counts': counts})
        write(a.out / 'capture-paths.json', rows)
        if counts != {'_joined_projection': 108, '_rope_cache': 108, '_compiled_tail': 104}:
            raise ValueError('Unexpected Graph capture paths')
    solution._capture = observed_capture
    return solution
contest.load_solution = observed_load
try:
    worker.run(a.out, 'C', a.mode)
except Exception as exc:
    write(a.out / 'failure.json', {'error': str(exc), 'traceback': traceback.format_exc()})
    traceback.print_exc()
    sys.exit(1)
