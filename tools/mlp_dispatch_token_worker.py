#!/usr/bin/env python3
"""One fresh A/C process: full generation, then separate full routing observation."""
import argparse
from collections import Counter
import hashlib
import inspect
import json
import marshal
from pathlib import Path
import random
import sys
import traceback
from types import FunctionType

from mlp_native_common import ROOT, sha, write
from mlp_dispatch_tokens_common import ENTRIES, SEED, validate_cases, verify_routes
sys.path.insert(0,str(ROOT))


def seed(torch):
    random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)


def cell(value):
    return (lambda: value).__closure__[0]


def observe(solution, torch, case, side):
    """Temporary observers only: original code object, arguments and operators retained."""
    counts=Counter(); stages={}; handles=[]; restore=[]
    for layer,block in enumerate(solution.model.transformer.h):
        signature=inspect.signature(type(block).forward)
        def entering(module,args,kwargs,layer=layer,signature=signature):
            bound=signature.bind(module,*args,**kwargs)
            past=bound.arguments.get('layer_past')
            stages[layer]='decode' if past is not None and len(past)==2 and past[0].shape[-2]>0 else 'prefill'
        handles.append(block.register_forward_pre_hook(entering,with_kwargs=True))
        for role in ('fc_in','fc_out'):
            def aten(module,args,layer=layer,role=role):
                x=args[0]; counts[layer,stages[layer],role,'aten',x.numel()//x.shape[-1]]+=1
            handles.append(getattr(block.mlp,role).register_forward_pre_hook(aten))
        if side=='C':
            original=block._mlp_decode
            closure=list(original.__closure__)
            for index,name in enumerate(original.__code__.co_freevars):
                if name not in ('fc_in','fc_out'): continue
                method=closure[index].cell_contents
                if getattr(method,'__name__',None)!='forward' or type(method.__self__).__name__!='LinearPlan':
                    raise ValueError('Decode callable is not the actual bound native LinearPlan.forward')
                def native(x,method=method,layer=layer,role=name):
                    counts[layer,stages[layer],role,'native',x.numel()//x.shape[-1]]+=1
                    return method(x)
                closure[index]=cell(native)
            wrapped=FunctionType(original.__code__,original.__globals__,original.__name__,
                                 original.__defaults__,tuple(closure))
            restore.append((block,original)); block._mlp_decode=wrapped
    try:
        seed(torch); solution.reset()
        outputs=solution.generate(case['prefixes'],case['new_tokens'])
        torch.cuda.synchronize()
    finally:
        for handle in handles: handle.remove()
        for block,original in restore: block._mlp_decode=original
    rows=[dict(layer=k[0],phase=k[1],role=k[2],path=k[3],M=k[4],calls=v)
          for k,v in sorted(counts.items())]
    return outputs,rows


def run(out,side):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    env=environment(torch);write(out/'environment-before.json',env);require_runtime(torch,env)
    if not str(env.get('arch','')).startswith('gfx936'): raise ValueError('Requires gfx936')
    seed(torch)
    solution=contest.load_solution(ROOT/ENTRIES[side],ROOT/'progen2/checkpoints/progen2-medium',
                                   ROOT/'progen2/tokenizer.json','cuda:0')
    metadata=solution.metadata
    for key in ('qk_joint_rope','qkv_grouped','rope_full_head_output','mlp_fusion_installed'):
        if metadata.get(key) is not True: raise ValueError('Missing integration component: '+key)
    if metadata['attention_backend']!='sdpa-math' or metadata['compile_enabled'] or metadata['kv_cache_optimization']:
        raise ValueError('Unexpected runtime component')
    blocks=list(solution.model.transformer.h)
    if len(blocks)!=27 or solution.model.training: raise ValueError('Require 27 eval blocks')
    if any(p.dtype!=torch.float32 for p in solution.model.parameters()): raise ValueError('Non-FP32 parameter')
    if any(hasattr(b,'_mlp_decode')!=(side=='C') for b in blocks): raise ValueError('Dispatch installation mismatch')
    source=Path(inspect.getsourcefile(type(solution.model.transformer)))
    if sha(source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'): raise ValueError('Unexpected model implementation')
    code_hash=lambda fn:hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest()
    runtime=dict(entry=ENTRIES[side],metadata=metadata,model_config=solution.model.config.to_dict(),
                 model_source_sha256=sha(source),tokenizer_sha256=sha(solution.tokenizer_path),
                 assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                         if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                 parameter_schema=[(n,list(p.shape),str(p.dtype)) for n,p in solution.model.named_parameters()],
                 attention_code=[code_hash(b.attn.forward.__func__) for b in blocks],
                 block_code=[code_hash(b.forward.__func__) for b in blocks],
                 generate_code=code_hash(type(solution).generate),reset_code=code_hash(type(solution).reset),
                 deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                 seed=SEED,decode='greedy restricted to the same 20 amino acids',
                 parameter_count=sum(p.numel() for p in solution.model.parameters()))
    write(out/'runtime.json',runtime)
    cases=json.loads((out.parent/'cases.json').read_text())['loads'];validate_cases(cases)
    token_map={x:solution.tokenizer.token_to_id(x) for x in contest.ALLOWED}
    if any(v is None or solution.tokenizer.id_to_token(v)!=k for k,v in token_map.items()):
        raise ValueError('Canonical output letters do not map one-to-one to model token IDs')
    write(out/'token-map.json',token_map)
    write(out/'inputs.json',[dict(load=c['id'],prefixes=c['prefixes'],
          encoded_prefixes=[solution.tokenizer.encode(x).ids for x in c['prefixes']],
          max_new_tokens=c['new_tokens'],seed=SEED) for c in cases])
    outputs=[];routes=[]
    with torch.inference_mode():
        # First pass: production entry with no route observers.
        for case in cases:
            contest.validate_prefixes(solution.tokenizer,case['prefixes'],case['batch_size'],case['prefix_tokens'])
            contest.validate_outputs(case['reference_outputs'],case['batch_size'],case['new_tokens'])
            seed(torch);solution.reset()
            print('FULL_TOKENS',side,case['id'],flush=True)
            value=solution.generate(case['prefixes'],case['new_tokens']);torch.cuda.synchronize()
            value=contest.validate_outputs(value,case['batch_size'],case['new_tokens'])
            outputs.append(dict(load=case['id'],outputs=value,
                                token_ids=[[token_map[x] for x in row] for row in value]))
            write(out/'outputs.json',outputs)
        # Second pass is numerical routing diagnosis, never a timing measurement.
        for case,original in zip(cases,outputs):
            print('ROUTE_OBSERVATION',side,case['id'],flush=True)
            value,rows=observe(solution,torch,case,side)
            route=dict(load=case['id'],rows=rows,outputs=value,
                       matches_uninstrumented=value==original['outputs'])
            routes.append(route);write(out/'routes.json',routes)
            route['check']=verify_routes(case,side,rows);write(out/'routes.json',routes)
            if not route['matches_uninstrumented']:
                raise ValueError('Observed replay differs from uninstrumented full generation')
    write(out/'environment-after.json',environment(torch))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side',choices=('A','C'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(exist_ok=False)
    status=dict(status='INCONCLUSIVE',side=args.side)
    try:
        run(args.out,args.side);status['status']='COMPLETED'
    except Exception as exc:
        status.update(error=str(exc),traceback=traceback.format_exc());traceback.print_exc()
    write(args.out/'status.json',status)
    sys.exit(0 if status['status']=='COMPLETED' else 1)
