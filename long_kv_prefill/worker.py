"""One unmodified benchmark process with out-of-timing capture and compile observation."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import sha, write
from full_step_graph_common import check_progress
from mlp_dispatch_token_worker import seed
import public_test as contest
contest.configure_runtime()
import torch
from torch._dynamo.utils import counters
import torch._inductor.compile_fx as compile_fx
import triton.compiler.compiler as triton_compiler
import mlp_native.runtime as native_runtime

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True, type=Path)
parser.add_argument('--entry', required=True, choices=('integration', 'combined'))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
if not torch.version.hip or not torch.cuda.is_available():
    raise RuntimeError('Real HIP/DCU required')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
seed(torch)
import torch.cuda.tunable as tunable
if tunable.is_enabled() or tunable.tuning_is_enabled():
    raise RuntimeError('TunableOp must be disabled for the screen')
if not str(torch.cuda.get_device_properties(0).gcnArchName).startswith('gfx936'):
    raise RuntimeError('The frozen native plans require gfx936')
counts = {'inductor': 0, 'triton': 0}
for module, name, label in ((compile_fx, 'compile_fx', 'inductor'), (triton_compiler, 'compile', 'triton')):
    original = getattr(module, name)
    def make_observer(original, label):
        def observed(*args, **kwargs):
            counts[label] += 1
            return original(*args, **kwargs)
        return observed
    setattr(module, name, make_observer(original, label))

native_load = native_runtime.load_native
def observed_native():
    native = native_load()
    sources = {'module_path': native.__file__, 'module_sha256': sha(native.__file__)}
    lib = native.library()
    if lib and Path(lib).is_file():
        sources.update(blas_path=lib, blas_sha256=sha(lib))
    write(args.out/'native-extension.json', sources)
    return native
native_runtime.load_native = observed_native

loads = json.loads((ROOT/'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
original_load, original_validate = contest.load_solution, contest.validate_outputs
holder, captures, observations = {}, [], []
def load(*a, **kw):
    solution = original_load(*a, **kw)
    holder['solution'] = solution
    write(args.out/'runtime.json', {'torch': torch.__version__, 'hip': torch.version.hip,
        'device': torch.cuda.get_device_name(0), 'device_arch': torch.cuda.get_device_properties(0).gcnArchName,
        'matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'tunable_enabled': tunable.is_enabled(), 'tunable_tuning': tunable.tuning_is_enabled(),
        'solution_metadata': solution.metadata})
    original_capture = solution._capture
    def capture():
        batch, capacity = solution._key
        route = solution.metadata['long_kv_attention_route']
        expected = 'long-tile128' if batch == 4 and capacity in (544, 576) else ('cap288' if capacity == 288 else 'math')
        function = getattr(solution._attention_fn, '__name__', '')
        if route != expected or (expected == 'long-tile128' and function != '_long_attention') or (expected == 'cap288' and function != 'fused_attention'):
            raise RuntimeError('Unexpected integration attention route')
        original_capture()
        captures.append({'batch': batch, 'capacity': capacity, 'route': route, 'attention_fn': function})
        write(args.out/'captures.json', captures)
    solution._capture = capture
    return solution

def validate(value, batch, tokens):
    value = original_validate(value, batch, tokens)
    i = len(observations)
    case, slot = loads[i // 6], i % 6
    phase = 'reference' if slot == 0 else ('warmup' if slot < 3 else 'measured')
    row = {'load': case['id'], 'phase': phase, 'compile_counts': dict(counts),
           'dynamo_stats': dict(counters['stats'])}
    if phase != 'reference':
        row['diagnostics'] = holder['solution'].diagnostics()
        check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    if phase == 'measured':
        if value != case['reference_outputs']:
            raise RuntimeError('NUMERICAL_FAILURE: measured complete tokens differ')
        if row['compile_counts'] != observations[-1]['compile_counts'] or row['dynamo_stats'] != observations[-1]['dynamo_stats']:
            raise RuntimeError('Compilation detected during a measured generation')
        prior = observations[i - (slot - 2)]['diagnostics']
        if any(row['diagnostics'][k] != prior[k] for k in ('capture_count', 'kv_pointers')):
            raise RuntimeError('Graph recapture or KV reallocation during measurement')
        row['tokens'] = value
    observations.append(row)
    write(args.out/'observations.json', observations)
    return value

contest.load_solution, contest.validate_outputs = load, validate
submission = 'submission' if args.entry == 'integration' else 'long_kv_prefill'
sys.argv = ['benchmark_inference.py', '--submission', submission, '--device', 'cuda:0',
            '--warmup', '2', '--repeat', '3', '--measurement-timestamps', '--output-root', str(args.out/'raw')]
runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
if len(observations) != 24 or len(captures) != 4:
    raise RuntimeError('Incomplete four-load observations')
write(args.out/'compiler-observation-scope.json', {'observed': ['torch._inductor.compile_fx.compile_fx', 'triton.compiler.compiler.compile', 'torch._dynamo counters.stats'],
                                                   'limitations': 'Other compiler entry points are not observed.'})
