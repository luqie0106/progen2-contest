"""Full Token/lifecycle gate or unchanged four-load Benchmark with observers."""
import argparse
import inspect
import json
from pathlib import Path
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from cap288_effective_length.runtime import install_run_cache
install_run_cache()
from mlp_native_common import write, sha
from full_step_graph_common import check_progress
from tools.multi_token_full import check_metrics
import public_test as contest

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--entry', choices=('control','candidate'), required=True)
p.add_argument('--mode', choices=('tokens','bench'), required=True)
p.add_argument('--submission', type=Path)
p.add_argument('--capture-callables', action='store_true')
args = p.parse_args()
args.out.mkdir(exist_ok=False)
contest.configure_runtime()
import torch
from mlp_native_environment import environment, require_runtime
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
before = environment(torch)
require_runtime(torch,before)
if not str(before['arch']).startswith('gfx936'):
    raise RuntimeError('This combination requires actual gfx936')
write(args.out/'environment-before.json',before)
cases = json.loads((args.out.parent/'cases.json').read_text())['loads']
entry = args.submission or ROOT/('load14_multi_token_attention/control' if args.entry=='control' else 'load14_multi_token_attention')
original_load, original_validate = contest.load_solution, contest.validate_outputs
holder, records, compilation = {}, [], []
import torch._inductor.compile_fx as compile_fx
import triton
import triton.compiler.compiler as triton_compiler
counts = dict(inductor=0,triton=0)
for module,name,label in ((compile_fx,'compile_fx','inductor'),(triton_compiler,'compile','triton')):
    original = getattr(module,name)
    def wrap(fn,kind):
        def call(*a,**kw):
            counts[kind] += 1
            return fn(*a,**kw)
        return call
    setattr(module,name,wrap(original,label))


def diagnostics(solution,case):
    if args.entry=='candidate':
        record=solution.route_diagnostics()
    else:
        record=dict(route='single-graph',graph=solution.diagnostics())
    if record['route']=='multi-k16':
        check_metrics(record['metrics'],case['batch_size'],case['prefix_tokens'],case['new_tokens'],16)
    else:
        check_progress(record['graph'],'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])
    return record


def load(*a,**kw):
    solution=original_load(*a,**kw)
    holder['solution']=solution
    if args.capture_callables:
        from load14_load23_scoped.observe import observe_capture
        observe_capture(solution,args.out)
    from mlp_native.runtime import load_native
    native=load_native()
    model_source=inspect.getsourcefile(type(solution.model.transformer))
    if sha(model_source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'):
        raise ValueError('Unexpected loaded model source')
    if any(p.dtype!=torch.float32 for p in solution.model.parameters()):
        raise ValueError('Require all model parameters FP32')
    write(args.out/'runtime.json',dict(entry=str(entry),metadata=solution.metadata,
          metadata_scope='after-input-independent-initialization',triton_version=triton.__version__,
          model_source_sha256=sha(model_source),
          assets={str(f.relative_to(solution.model_dir)):sha(f) for f in sorted(solution.model_dir.glob('*'))
                  if f.is_file() and f.suffix in ('.json','.bin','.safetensors')},
          tokenizer_sha256=sha(solution.tokenizer_path),native_path=native.__file__,native_sha256=sha(native.__file__)))
    return solution


def validate(outputs,batch,tokens):
    outputs=original_validate(outputs,batch,tokens)
    index=len(records)
    case=cases[index//9]
    slot=index%9
    phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
    row=dict(load=case['id'],phase=phase,outputs=outputs)
    if slot:
        row['diagnostics']=diagnostics(holder['solution'],case)
        if phase=='measured' and outputs!=case['reference_outputs']:
            raise ValueError('NUMERICAL_FAILURE: measured Token mismatch')
    records.append(row)
    compilation.append(dict(counts))
    write(args.out/'outputs.json',records)
    write(args.out/'compile-observations.json',compilation)
    return outputs


try:
    contest.load_solution=load
    if args.mode=='tokens':
        model=load(entry,ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
        for case in cases:
            model.reset()
            outputs=original_validate(model.generate(case['prefixes'],case['new_tokens']),case['batch_size'],case['new_tokens'])
            records.append(dict(load=case['id'],outputs=outputs,diagnostics=diagnostics(model,case)))
            write(args.out/'outputs.json',records)
            if outputs!=case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: complete public Token mismatch')
        lifecycle=[]
        for index in (0,3,1,2,0):
            case=cases[index]
            outputs=model.generate(case['prefixes'],case['new_tokens'])
            lifecycle.append(dict(load=case['id'],outputs=outputs,diagnostics=diagnostics(model,case)))
            write(args.out/'lifecycle.json',lifecycle)
            if outputs!=case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: request lifecycle Token mismatch')
    else:
        contest.validate_outputs=validate
        sys.argv=['benchmark_inference.py','--submission',str(entry),'--device','cuda:0',
                  '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(args.out/'raw')]
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
        if len(records)!=36:
            raise ValueError('Incomplete benchmark records')
except BaseException:
    write(args.out/'failure.json',dict(error=traceback.format_exc()))
    traceback.print_exc()
    sys.exit(1)
finally:
    write(args.out/'environment-after.json',environment(torch))
