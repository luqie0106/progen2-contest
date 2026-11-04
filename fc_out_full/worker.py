"""Adapter around existing full-Graph worker; no benchmark timer changes."""
import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from linear_budget.probe import write
from load23_subset.config import enabled

p=argparse.ArgumentParser();p.add_argument('--arm',choices=('A','B','C'),required=True)
p.add_argument('--mode',choices=('tokens','bench'),required=True);p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
import public_test as contest
contest.configure_runtime()
from load23_joined.solution import Solution as Joined
from long_kv_attention.solution import Solution as Original
from fc_out_full.fc_callable import FixedFCOut
from fc_out_splitk4.probe import metadata
original_load=contest.load_solution
holder={};routes=[];kernels={}


def load(submission,*a,**kw):
    package=dict(A='long_kv_attention',B='load23_subset',C='fc_out_full')[args.arm]
    solution=original_load(ROOT/package,*a,**kw);holder['solution']=solution
    generate=solution.generate
    def observed_generate(prefixes,max_new_tokens):
        holder['generated']=int(max_new_tokens)
        return generate(prefixes,max_new_tokens)
    solution.generate=observed_generate
    allocate=solution._allocate
    def checked_allocate(batch,capacity):
        allocate(batch,capacity)
        active=args.arm!='A' and enabled(batch,capacity,holder['generated'])
        expected=Joined._joined_projection if active else Original._joined_projection
        if solution._joined_projection.__func__ is not expected:raise ValueError('Wrong actual projection route')
        attention_active=getattr(solution._attention_fn,'__self__',None) is solution and solution._attention_fn.__name__=='fused_attention'
        if attention_active!=(active and batch==8):raise ValueError('Wrong actual Attention route')
        new_fc=args.arm=='C' and active
        for layer,parts in enumerate(solution._joined_parts):
            fn=parts['fc_out']
            if new_fc:
                if fn is not solution._fixed_fc_out[layer]:raise ValueError('Wrong split-K4 binding')
            elif isinstance(fn,FixedFCOut) or type(getattr(fn,'__self__',None)).__name__!='LinearPlan':
                raise ValueError('Original fc_out was not retained')
    solution._allocate=checked_allocate
    capture=solution._capture
    def observed_capture():
        saved=tuple(x['fc_out'] for x in solution._joined_parts)
        counts=dict(native=0,splitk4=0)
        def wrapper(fn):
            kind='splitk4' if isinstance(fn,FixedFCOut) else 'native'
            def call(x):counts[kind]+=1;return fn(x)
            return call
        for parts,fn in zip(solution._joined_parts,saved):parts['fc_out']=wrapper(fn)
        try:capture()
        finally:
            for parts,fn in zip(solution._joined_parts,saved):parts['fc_out']=fn
        batch,capacity=solution._key
        active=args.arm!='A' and enabled(batch,capacity,holder['generated'])
        new_fc=args.arm=='C' and active
        if counts!=dict(native=0 if new_fc else 108,splitk4=108 if new_fc else 0):
            raise ValueError('Unexpected actual fc_out capture calls')
        routes.append(dict(batch=batch,capacity=capacity,prefix=capacity-holder['generated'],
                           generated=holder['generated'],load23_enabled=active,fc_out_enabled=new_fc,fc_calls=counts))
        write(args.out/'routes.json',routes)
        if new_fc:
            compiled=solution._fixed_fc_out[0].compiled
            kernels[str(batch)]={name:metadata(k,args.out,batch,name) for name,k in zip(('partial','finish'),compiled)}
            write(args.out/'candidate-kernels.json',kernels)
    solution._capture=observed_capture
    return solution


contest.load_solution=load
sys.argv=['worker.py','--out',str(args.out),'--entry','integration','--mode',args.mode]
runpy.run_path(str(ROOT/'long_kv_attention/worker.py'),run_name='__main__')

if args.mode=='tokens':
    # Additional untimed requests preserve the existing five-request lifecycle.
    from full_step_graph_common import check_progress
    import torch
    solution=holder['solution'];cases=json.loads((args.out.parent/'cases.json').read_text())['loads']
    rows=[]
    reference=None if args.arm=='A' else json.loads((args.out.parent/'tokens-A/boundary.json').read_text())
    for batch,case in ((4,cases[2]),(8,cases[1])):
        first=None
        for slot in range(3):
            if slot!=1:prefixes,tokens=case['prefixes'],case['new_tokens']
            elif batch==4:prefixes,tokens=cases[3]['prefixes'],32
            else:prefixes,tokens=[p+x[0] for p,x in zip(case['prefixes'],first)],255
            length=len(solution.tokenizer.encode(prefixes[0]).ids)
            if length+tokens!=(544 if batch==4 else 288):raise ValueError('Boundary request capacity differs')
            outputs=solution.generate(prefixes,tokens)
            outputs=contest.validate_outputs(outputs,batch,tokens)
            if not bool(torch.isfinite(solution._last_logits).all()):raise ValueError('Nonfinite boundary logits')
            diag=solution.diagnostics();check_progress(diag,'C',batch,length,tokens)
            if slot==0:first=outputs
            if slot in (0,2) and outputs!=case['reference_outputs']:raise ValueError('NUMERICAL_FAILURE: boundary public request')
            if reference is not None and outputs!=reference[len(rows)]['outputs']:
                raise ValueError('NUMERICAL_FAILURE: same-capacity boundary differs from A')
            rows.append(dict(batch=batch,prefix=length,generated=tokens,outputs=outputs,diagnostics=diag))
            write(args.out/'boundary.json',rows)
    from mlp_native_environment import environment
    write(args.out/'boundary-environment-after.json',environment(torch))
else:
    import statistics
    import time
    import torch
    solution=holder['solution']
    memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                scope='process lifetime including initialization/compilation/capture')
    shape=solution._key;pointers=[t.data_ptr() for t in (*solution._keys,*solution._values)];xs=[]
    for _ in range(21):
        start=time.perf_counter_ns()
        for _ in range(1000):solution._allocate(*shape)
        xs.append((time.perf_counter_ns()-start)/1000)
    if pointers!=[t.data_ptr() for t in (*solution._keys,*solution._values)]:raise ValueError('Engineering probe reallocated KV')
    write(args.out/'engineering.json',dict(memory=memory,steady_allocate=dict(shape=list(shape),samples_ns=xs,
        median_ns=statistics.median(xs),scope='whole warmed _allocate with observers after all timers; final Load4 inactive shape')))
