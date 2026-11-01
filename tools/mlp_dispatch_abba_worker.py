#!/usr/bin/env python3
"""One fresh benchmark process; record validated outputs strictly outside its timer."""
import argparse
import hashlib
import inspect
import marshal
import os
from pathlib import Path
import runpy
import sys
import traceback

from mlp_native_common import ROOT,sha,write
from mlp_dispatch_abba_common import CONFIG,RUNTIME_FIELDS,TOKEN_SESSION,read
from mlp_dispatch_token_worker import seed
sys.path.insert(0,str(ROOT))


def run(out,side):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    prior=out.parent/'gate2-prerequisite/results/mlp-dispatch-gate2/stability-repeat01'
    env=environment(torch);write(out/'environment-before.json',env);require_runtime(torch,env)
    if env!=read(prior,'environment-before.json'):raise ValueError('Environment differs from accepted Gate2')
    cases=read(out.parent,'cases.json')['loads'];records=[]
    original_load=contest.load_solution;original_validate=contest.validate_outputs
    token_map={}

    def load(*args,**kwargs):
        seed(torch)
        solution=original_load(*args,**kwargs)
        blocks=list(solution.model.transformer.h)
        if len(blocks)!=27 or solution.model.training:raise ValueError('Expected 27 eval blocks')
        if any(p.dtype!=torch.float32 for p in solution.model.parameters()):raise ValueError('Non-FP32 parameter')
        if any(hasattr(b,'_mlp_decode')!=(side=='C') for b in blocks):raise ValueError('Wrong actual dispatch installation')
        plans=[]
        if side=='C':
            from mlp_native.runtime import load_native
            native=load_native()
            library=dict(library=native.library(),library_sha256=sha(native.library()),version=native.version())
            if library!=read(prior,'native-runtime.json'):raise ValueError('Native library differs from Gate2')
            for layer,b in enumerate(blocks):
                cells=dict(zip(b._mlp_decode.__code__.co_freevars,(c.cell_contents for c in b._mlp_decode.__closure__)))
                for role in ('fc_in','fc_out'):
                    method=cells[role]
                    if getattr(method,'__name__',None)!='forward' or type(method.__self__).__name__!='LinearPlan':
                        raise ValueError('Decode callable is not native LinearPlan.forward')
                    plans.append(dict(layer=layer,role=role,callable='LinearPlan.forward'))
            write(out/'native-runtime.json',library)
        source=Path(inspect.getsourcefile(type(solution.model.transformer)))
        code_hash=lambda fn:hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest()
        runtime=dict(entry=CONFIG['entries'][side],metadata=solution.metadata,pid=os.getpid(),
                     model_config=solution.model.config.to_dict(),model_source_sha256=sha(source),
                     tokenizer_sha256=sha(solution.tokenizer_path),
                     assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                             if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                     parameter_schema=[(n,list(p.shape),str(p.dtype)) for n,p in solution.model.named_parameters()],
                     attention_code=[code_hash(b.attn.forward.__func__) for b in blocks],
                     block_code=[code_hash(b.forward.__func__) for b in blocks],
                     generate_code=code_hash(type(solution).generate),reset_code=code_hash(type(solution).reset),
                     deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                     seed=CONFIG['seed'],decode='greedy restricted to the same 20 amino acids',
                     parameter_count=sum(p.numel() for p in solution.model.parameters()),native_plans=plans)
        expected=read(prior/TOKEN_SESSION,side+'/runtime.json')
        # JSON canonicalization makes tuple/list parameter-schema representation equal.
        write(out/'runtime.json',runtime);runtime=read(out,'runtime.json')
        for key in (*RUNTIME_FIELDS,'entry','metadata'):
            if runtime[key]!=expected[key]:raise ValueError('Runtime differs from Token acceptance: '+key)
        token_map.update({x:solution.tokenizer.token_to_id(x) for x in contest.ALLOWED})
        if (len(set(token_map.values()))!=20 or None in token_map.values()
                or any(solution.tokenizer.id_to_token(v)!=k for k,v in token_map.items())):
            raise ValueError('Invalid canonical token map')
        write(out/'token-map.json',token_map)
        write(out/'inputs.json',[dict(load=c['id'],prefixes=c['prefixes'],
              encoded_prefixes=[solution.tokenizer.encode(x).ids for x in c['prefixes']],
              max_new_tokens=c['new_tokens'],seed=CONFIG['seed']) for c in cases])
        return solution

    def validate(value,batch,tokens):
        # benchmark_inference calls this after elapsed is captured, never in generate.
        value=original_validate(value,batch,tokens)
        index=len(records);case=cases[index//9];slot=index%9
        phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
        iteration=0 if slot==0 else slot if slot<=3 else slot-3
        row=dict(load=case['id'],phase=phase,iteration=iteration,outputs=value,
                 token_ids=[[token_map[x] for x in seq] for seq in value])
        if phase=='measured':
            from mlp_dispatch_tokens_common import compare_tokens
            reference=[[token_map[x] for x in seq] for seq in case['reference_outputs']]
            row['comparison']=compare_tokens(case,row['token_ids'],reference)
        records.append(row);write(out/'validated-outputs.json',records)
        if phase=='measured' and row['comparison']['same']!=row['comparison']['total']:
            raise ValueError('NUMERICAL_FAILURE: measured full output differs from public reference')
        return value

    contest.load_solution=load;contest.validate_outputs=validate
    try:
        sys.argv=['benchmark_inference.py','--submission',CONFIG['entries'][side],'--device','cuda:0',
                  '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(out/'raw')]
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
        if len(records)!=36:raise ValueError('Incomplete benchmark output validation records')
    finally:
        contest.load_solution=original_load;contest.validate_outputs=original_validate
        write(out/'environment-after.json',environment(torch))
    if read(out,'environment-after.json')!=read(prior,'environment-after.json'):
        raise ValueError('Environment/library identity differs after benchmark')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--side',choices=('A','C'),required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(exist_ok=False)
    status=dict(status='INCONCLUSIVE',side=args.side)
    try:run(args.out,args.side);status['status']='COMPLETED'
    except Exception as exc:
        status.update(status='NUMERICAL_FAILURE' if 'NUMERICAL_FAILURE' in str(exc) else 'INCONCLUSIVE',
                      error=str(exc),traceback=traceback.format_exc());traceback.print_exc()
    write(args.out/'status.json',status)
    sys.exit(0 if status['status']=='COMPLETED' else 1)
