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
import mlp_native.runtime as native_runtime
from mlp_native_common import sha
from compiled_decode_tail.compat import installed_metadata
from mlp_native_common import write

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--entry', choices=('control', 'candidate'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = p.parse_args()
args.out.mkdir(exist_ok=False)
worker.ENTRIES['C'] = 'joined_inductor_dataflow_tail' if args.entry == 'control' else 'attention_cap288'
worker.installed_metadata = installed_metadata
full_step_graph_kernel_check.check = lambda solution, out: {'status': 'not repeated; unrelated RoPE probe'}
original_load = contest.load_solution
original_validate = contest.validate_outputs
holder, captures, compilation = {}, [], []
# Observe both Inductor's compiler entry and Triton's compilation entry.
# Counters are read only after each generate has stopped being timed.
import torch._inductor.compile_fx as compile_fx
import triton.compiler.compiler as triton_compiler
compile_counts = {'inductor': 0, 'triton': 0}
for module, name, label in ((compile_fx, 'compile_fx', 'inductor'),
                            (triton_compiler, 'compile', 'triton')):
    original_compile = getattr(module, name)
    def wrap_compile(original, kind):
        def call(*a, **kw):
            compile_counts[kind] += 1
            return original(*a, **kw)
        return call
    setattr(module, name, wrap_compile(original_compile, label))
native_load = native_runtime.load_native
def observed_native():
    native = native_load()
    write(args.out/'native-extension.json', {'path': native.__file__, 'sha256': sha(native.__file__)})
    return native
native_runtime.load_native = observed_native


def load(*a, **kw):
    solution = original_load(*a, **kw)
    holder['solution'] = solution
    capture = solution._capture
    def observed_capture():
        import torch.nn.functional as F
        capacity = solution._key[1]
        expected = 'fused' if args.entry == 'candidate' and capacity == 288 else 'math'
        counts = {'fused': 0, 'math': 0}
        names = ('_joined_projection', '_rope_cache', '_compiled_tail')
        originals = {name: getattr(solution, name) for name in names}
        paths = {name: 0 for name in names}
        def wrap_path(name):
            def call(*a, **kw):
                paths[name] += 1
                return originals[name](*a, **kw)
            return call
        for name in names:
            setattr(solution, name, wrap_path(name))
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
                from joined_inductor_dataflow_tail.solution import Solution as Control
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
            for name, value in originals.items(): setattr(solution, name, value)
        if paths != {'_joined_projection': 108, '_rope_cache': 108, '_compiled_tail': 104}:
            raise ValueError('Unexpected integration capture paths')
        captures.append({'batch': solution._key[0], 'capacity': capacity,
                         'expected': expected, 'integration_paths': paths, **counts})
        write(args.out/'capture-paths.json', captures)
        if counts[expected] != 108 or counts['math' if expected == 'fused' else 'fused'] != 0:
            raise ValueError('Unexpected observed attention calls during capture')
    solution._capture = observed_capture
    return solution


def validate(value, batch, tokens):
    value = original_validate(value, batch, tokens)
    solution = holder.get('solution')
    if args.mode == 'bench' and solution is not None:
        compilation.append(dict(compile_counts))
        write(args.out/'compile-observations.json', compilation)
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
