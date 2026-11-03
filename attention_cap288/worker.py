"""Run the existing full-Graph token/benchmark worker with capture-only route observation."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT)]
import public_test as contest
import full_step_graph_worker as worker
import full_step_graph_kernel_check
from compiled_decode_tail.compat import installed_metadata
from mlp_native_common import write

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--entry', choices=('control', 'candidate'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = p.parse_args()
args.out.mkdir(exist_ok=False)
worker.ENTRIES['C'] = 'graph_dataflow_compiled_tail' if args.entry == 'control' else 'attention_cap288'
worker.installed_metadata = installed_metadata
full_step_graph_kernel_check.check = lambda solution, out: {'status': 'not repeated; unrelated RoPE probe'}
original_load = contest.load_solution
original_validate = contest.validate_outputs
holder, captures = {}, []


def load(*a, **kw):
    solution = original_load(*a, **kw)
    holder['solution'] = solution
    capture = solution._capture
    def observed_capture():
        import torch.nn.functional as F
        capacity = solution._key[1]
        expected = 'fused' if args.entry == 'candidate' and capacity == 288 else 'math'
        counts = {'fused': 0, 'math': 0}
        if args.entry == 'candidate' and capacity == 288:
            if solution._step.__func__ is not type(solution)._fused_step:
                raise ValueError('Expected fused decode step')
            original = solution._attention_fn
            if original.__name__ != 'fused_attention':
                raise ValueError('Unexpected capacity dispatch')
            def observe(*a, **kw):
                counts['fused'] += 1
                return original(*a, **kw)
            solution._attention_fn = observe
        else:
            if args.entry == 'candidate':
                from graph_dataflow_compiled_tail.solution import Solution as Control
                if solution._step.__func__ is not Control._step:
                    raise ValueError('Expected exact control decode step')
            original = F.scaled_dot_product_attention
            def observe(*a, **kw):
                counts['math'] += 1
                return original(*a, **kw)
            F.scaled_dot_product_attention = observe
        try:
            capture()
        finally:
            if args.entry == 'candidate' and capacity == 288: solution._attention_fn = original
            else: F.scaled_dot_product_attention = original
        captures.append({'batch': solution._key[0], 'capacity': capacity,
                         'expected': expected, **counts})
        write(args.out/'capture-paths.json', captures)
        if counts[expected] != 108 or counts['math' if expected == 'fused' else 'fused'] != 0:
            raise ValueError('Unexpected observed attention calls during capture')
    solution._capture = observed_capture
    return solution


def validate(value, batch, tokens):
    value = original_validate(value, batch, tokens)
    solution = holder.get('solution')
    if args.mode == 'tokens' and solution is not None and solution._request:
        import torch
        if not all(bool(torch.isfinite(t).all()) for t in (*solution._keys, *solution._values)):
            raise ValueError('NUMERICAL_FAILURE: nonfinite KV cache')
    return value


contest.load_solution = load
contest.validate_outputs = validate
try:
    worker.run(args.out, 'C', args.mode)
except Exception as exc:
    write(args.out/'failure.json', {'error': str(exc), 'traceback': traceback.format_exc()})
    traceback.print_exc()
    sys.exit(1)
