"""Run the existing full-Graph token/benchmark worker with capture-only route observation."""
import argparse
import json
import os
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
p.add_argument('--entry', choices=('control', 'candidate', 'integration'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = p.parse_args()
args.out.mkdir(exist_ok=False)
worker.ENTRIES['C'] = {'control': 'attention_cap288', 'candidate': 'long_kv_attention',
                       'integration': 'submission'}[args.entry]
worker.installed_metadata = installed_metadata

def lifecycle(cases):
    a, b = cases[2], cases[0]
    def req(case, tokens):
        return dict(batch=case['batch_size'], prefixes=case['prefixes'],
                    length=case['prefix_tokens'], tokens=tokens)
    return [req(a, a['new_tokens']), req(b, 8), req(a, a['new_tokens']),
            req(b, 8), req(a, a['new_tokens'])]
worker.lifecycle = lifecycle
full_step_graph_kernel_check.check = lambda solution, out: {'status': 'not repeated; unrelated RoPE probe'}
original_load = contest.load_solution
original_validate = contest.validate_outputs
holder, captures, compilation = {}, [], []
formal_path = os.environ.get('LONG_KV_FORMAL_PREREQUISITE')
formal = json.loads(Path(formal_path).read_text()) if formal_path else None
if formal:
    import mlp_native_environment as environment_module
    original_environment = environment_module.environment
    def checked_environment(torch):
        record = original_environment(torch)
        if any(record[k] != v for k, v in formal['environment'].items()):
            raise ValueError('Environment differs from the accepted token screen')
        return record
    environment_module.environment = checked_environment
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
    if formal and sha(native.__file__) != formal['native_extension']['sha256']:
        raise ValueError('JIT binary differs from token-screen binary; inspect or revalidate before reuse')
    return native
native_runtime.load_native = observed_native


def load(*a, **kw):
    solution = original_load(*a, **kw)
    holder['solution'] = solution
    capture = solution._capture
    def observed_capture():
        import torch.nn.functional as F
        capacity = solution._key[1]
        expected = 'cap288' if capacity == 288 else ('long' if args.entry != 'control' and capacity in (544, 576) and solution._key[0] == 4 else 'math')
        counts = {'cap288': 0, 'long': 0, 'math': 0}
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
        if expected != 'math':
            if solution._step.__func__ is not type(solution)._fused_step:
                raise ValueError('Expected fused decode step')
            original = solution._attention_fn
            if original.__name__ != ('fused_attention' if expected == 'cap288' else '_long_attention'):
                raise ValueError('Unexpected capacity dispatch')
            def observe(*a, **kw):
                counts[expected] += 1
                return original(*a, **kw)
            solution._attention_fn = observe
        else:
            original = F.scaled_dot_product_attention
            def observe(*a, **kw):
                counts['math'] += 1
                return original(*a, **kw)
            F.scaled_dot_product_attention = observe
        try:
            capture()
        finally:
            if expected != 'math': solution._attention_fn = original
            else: F.scaled_dot_product_attention = original
            for name, value in originals.items(): setattr(solution, name, value)
        if paths != {'_joined_projection': 108, '_rope_cache': 108, '_compiled_tail': 104}:
            raise ValueError('Unexpected integration capture paths')
        captures.append({'batch': solution._key[0], 'capacity': capacity,
                         'expected': expected, 'integration_paths': paths, **counts})
        write(args.out/'capture-paths.json', captures)
        if counts[expected] != 108 or any(value for name, value in counts.items() if name != expected):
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
