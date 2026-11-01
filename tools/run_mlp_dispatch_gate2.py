#!/usr/bin/env python3
"""Independent 24-case Gate2. No solution search, model benchmark or profiler."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import traceback
from types import FunctionType

from mlp_native_common import ROOT,sha,write
from mlp_dispatch_gate2_common import CONFIG,TOKEN_ARCHIVE_SHA256,TOKEN_SESSION,evaluate
from run_mlp_block_dispatch import (capture,map_tensors,check_tree,checkout_identity,validate_checkout)
from mlp_routing_overhead import clone_holder
from run_mlp_dispatch_tokens import verify_implementation
from review_mlp_dispatch_tokens import review as token_review
from mlp_native_screen import abba
sys.path.insert(0,str(ROOT))


def prerequisite(out,identity):
    archive=ROOT/'reports/mlp-block-dispatch/20261101-175606/artifacts/20261101-175606.raw-results.tar.gz'
    if sha(archive)!=TOKEN_ARCHIVE_SHA256:raise ValueError('Prior Token archive hash differs')
    target=out/'token-prerequisite';target.mkdir()
    with tarfile.open(archive) as tf:
        for item in tf.getmembers():
            name=Path(item.name)
            if name.is_absolute() or '..' in name.parts or not(item.isdir() or item.isfile()):
                raise ValueError('Unexpected prerequisite archive member')
            destination=target/name
            if item.isdir():destination.mkdir(parents=True,exist_ok=True)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                with destination.open('xb') as file:file.write(tf.extractfile(item).read())
    report=token_review(target/TOKEN_SESSION)
    write(out/'token-prerequisite-review.json',report)
    if report['verdict']!='TOKEN_PASS':raise ValueError('Prior complete Token acceptance not valid')
    implementation=verify_implementation(identity);write(out/'implementation.json',implementation)
    if not implementation['matches_frozen_implementation']:raise ValueError('Frozen candidate changed')
    token_identity=json.loads((target/TOKEN_SESSION/'identity.json').read_text())
    helpers=('tools/mlp_native_common.py','tools/mlp_native_screen.py',
             'tools/run_mlp_block_dispatch.py','tools/mlp_routing_overhead.py')
    if any(identity['sources'][name]!=token_identity['sources'][name] for name in helpers):
        raise ValueError('Existing statistics/capture helpers changed since Token acceptance')
    return target/TOKEN_SESSION


def routes(block,args,kwargs,side):
    paths=[];handles=[];original=getattr(block,'_mlp_decode',None)
    for role in ('fc_in','fc_out'):
        def aten(module,args,role=role):paths.append(dict(role=role,path='aten',M=args[0].numel()//args[0].shape[-1]))
        handles.append(getattr(block.mlp,role).register_forward_pre_hook(aten))
    try:
        if side=='C':
            closure=list(original.__closure__)
            for index,name in enumerate(original.__code__.co_freevars):
                if name not in ('fc_in','fc_out'):continue
                method=closure[index].cell_contents
                if getattr(method,'__name__',None)!='forward' or type(method.__self__).__name__!='LinearPlan':
                    raise ValueError('Expected actual bound native forward')
                def observed(x,method=method,role=name):
                    paths.append(dict(role=role,path='native',M=x.numel()//x.shape[-1]))
                    return method(x)
                closure[index]=(lambda value:lambda:value)(observed).__closure__[0]
            block._mlp_decode=FunctionType(original.__code__,original.__globals__,original.__name__,original.__defaults__,tuple(closure))
        block(*args,**kwargs)
    finally:
        for handle in handles:handle.remove()
        if original is not None:block._mlp_decode=original
    return paths


def run(out,torch,contest,prior):
    from mlp_native.runtime import load_native
    from mlp_block_dispatch.core import install
    from mlp_dispatch_tokens_common import SEED,validate_cases
    from mlp_native_environment import environment
    random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    solution,saved=capture(out,torch,contest)
    token_runtime=json.loads((prior/'A/runtime.json').read_text())
    model=json.loads((out/'model-runtime.json').read_text())
    if (model['config']!=token_runtime['model_config'] or model['model_source_sha256']!=token_runtime['model_source_sha256']
            or model['tokenizer_sha256']!=token_runtime['tokenizer_sha256']
            or {Path(k).name:v for k,v in model['assets'].items()}!=token_runtime['assets']):
        raise ValueError('Model/config/weights/tokenizer differ from Token acceptance')
    native=load_native()
    write(out/'native-runtime.json',dict(library=native.library(),library_sha256=sha(native.library()),version=native.version()))
    holder=clone_holder(torch,solution.model);installed=install(holder,native,'C')
    if installed!=27:raise ValueError('Candidate not installed on all blocks')
    cases=json.loads((out/'cases.json').read_text())['loads'];validate_cases(cases)
    expected={f'{c["id"]}:{layer}:{phase}' for c in cases for layer in CONFIG['layers'] for phase in ('prefill','decode')}
    if set(saved)!=expected:raise ValueError('Incomplete 24-case real capture')
    numerical=[];observed=[];jobs=[]
    for key,sample in sorted(saved.items()):
        args=map_tensors(torch,sample['args'],'cuda:0');kwargs=map_tensors(torch,sample['kwargs'],'cuda:0')
        a=solution.model.transformer.h[sample['layer']];c=holder.transformer.h[sample['layer']]
        for role in ('fc_in','fc_out'):
            for attr in ('weight','bias'):
                if getattr(getattr(a.mlp,role),attr) is not getattr(getattr(c.mlp,role),attr):
                    raise ValueError('A/C parameters not shared')
        if a.mlp.act is not c.mlp.act or a.mlp.dropout is not c.mlp.dropout:raise ValueError('Activation/dropout differ')
        bound=inspect.signature(type(a).forward).bind(a,*args,**kwargs);bound.apply_defaults()
        x=bound.arguments['hidden_states'];past=bound.arguments['layer_past']
        phase='decode' if past is not None and len(past)==2 and past[0].shape[-2]>0 else 'prefill'
        if phase!=sample['phase']:raise ValueError('Actual phase differs from capture')
        normalized=a.ln_1(x)
        for side,block in (('A',a),('C',c)):
            paths=routes(block,args,kwargs,side)
            path='native' if side=='C' and phase=='decode' else 'aten'
            expected_paths=[dict(role=role,path=path,M=sample['M']) for role in ('fc_in','fc_out')]
            if paths!=expected_paths:raise ValueError('Actual route mismatch: '+str(paths))
            observed.append(dict(case=key,side=side,paths=paths))
        write(out/'routes.json',observed)
        fns={'block':(lambda a=a,args=args,kwargs=kwargs:a(*args,**kwargs),
                      lambda c=c,args=args,kwargs=kwargs:c(*args,**kwargs)),
             'mlp_bound':(lambda m=a.mlp,x=normalized:m(x),
                          lambda fn=(c._mlp_decode if phase=='decode' else c.mlp),x=normalized:fn(x))}
        for scope,(aa,cc) in fns.items():
            values=dict(A0=aa(),C0=cc(),A1=aa(),C1=cc())
            try:
                checks={name:check_tree(torch,values[left],values[right])
                        for name,left,right in [('cross0','A0','C0'),('cross1','A1','C1'),
                                                ('repeatA','A0','A1'),('repeatC','C0','C1')]}
            except Exception:
                torch.save(dict(case=key,scope=scope,input=map_tensors(torch,(args,kwargs),'cpu'),
                                outputs=map_tensors(torch,values,'cpu')),out/'numerical-failure.pt')
                raise
            numerical.append(dict(case=key,scope=scope,checks=checks));write(out/'numerical.json',numerical)
            jobs.append((key,sample,scope,aa,cc))
    write(out/'installation.json',dict(blocks=installed,parameter_sharing=True,
          phase_selection='Actual block; mlp_bound selection explicitly outside timing',
          all_numerical_before_timing=True))
    results=[]
    with (out/'raw.jsonl').open('x') as file:
        for key,sample,scope,aa,cc in jobs:
            print('GATE2',key,scope,flush=True)
            raw=abba(torch,aa,cc,CONFIG['blocks'],CONFIG['repeats'])
            for leg,row in enumerate(raw):
                file.write(json.dumps(dict(case=key,scope=scope,leg=leg,**row))+'\n')
            file.flush()
            results.append(dict(case=key,layer=sample['layer'],phase=sample['phase'],M=sample['M'],
                                scope=scope,**evaluate(sample['phase'],raw)))
            write(out/'gate2-cases.json',results)
    env=environment(torch);write(out/'environment-after.json',env)
    return all(r['passed'] for r in results)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    identity=checkout_identity();write(out/'identity.json',identity);write(out/'config.json',CONFIG)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    status=dict(verdict='INCONCLUSIVE',hardware='NOT_RUN',benchmark='NOT_RUN',profiler='NOT_RUN')
    try:
        validate_checkout(identity);prior=prerequisite(out,identity)
        # Declared process startup settings, before importing Torch.
        os.environ.update(PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                          PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1')
        import public_test as contest
        contest.configure_runtime()
        import torch
        from mlp_native_environment import environment,require_runtime
        env=environment(torch);write(out/'environment-before.json',env);require_runtime(torch,env)
        prior_env=json.loads((prior/'A/environment-before.json').read_text())
        for key in ('torch','hip','arch','device','precision','blas_preference','dtk_root','dtk_version_files'):
            if env[key]!=prior_env[key]:raise ValueError('Runtime differs from Token acceptance: '+key)
        status['hardware']='STARTED'
        with torch.inference_mode():passed=run(out,torch,contest,prior)
        status.update(verdict='GATE2_PASS' if passed else 'GATE2_FAILURE',hardware='MEASURED')
    except Exception as exc:
        status.update(error=str(exc),traceback=traceback.format_exc());traceback.print_exc()
        if 'NUMERICAL_FAILURE' in str(exc):status['verdict']='NUMERICAL_FAILURE'
    after=checkout_identity();write(out/'identity-after.json',after)
    if after!=identity:status.update(verdict='INCONCLUSIVE',identity_error='Checkout changed during execution')
    write(out/'status.json',status)
    write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print(json.dumps(status,indent=2))
    return 0 if status['verdict']=='GATE2_PASS' else 1


if __name__=='__main__':sys.exit(main())
