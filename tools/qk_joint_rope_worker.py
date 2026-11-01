#!/usr/bin/env python3
"""Same-process runtime audit around existing model/Profiler/Benchmark tools."""
import argparse
import json
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import public_test as contest
from qkv_combination_worker import identity as grouped_identity


def identity(solution, entry):
    from qk_joint_rope.core import apply_joint
    expected=entry=='qk_joint_rope'
    data=grouped_identity(solution,'qkv_fp32_optimized')
    observed=[]
    for name,m in solution.model.named_modules():
        if type(m).__name__!='ProGenAttention': continue
        inner=m.forward.__func__.__kwdefaults__['_forward'].__func__
        assert bool(getattr(m,'_qk_joint_rope',False))==expected
        assert ('apply_joint'in inner.__code__.co_names)==expected
        assert ('apply_full_head'in inner.__code__.co_names)!=expected
        if expected: assert inner.__globals__['apply_joint'] is apply_joint
        observed.append(dict(path=name,joint=expected))
    assert len(observed)==27
    assert bool(solution.metadata.get('qk_joint_rope',False))==expected
    data.update(entry=entry,joint_modules=observed)
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('numeric','bench','profile'),required=True)
    p.add_argument('--entry',choices=('qkv_fp32_optimized','qk_joint_rope'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--load')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    original=contest.load_solution
    generated_records=[]
    def load(*a,**kw):
        solution=original(*a,**kw)
        (args.out/'runtime.json').write_text(json.dumps(identity(solution,args.entry),indent=2)+'\n')
        if args.mode=='bench':
            generate=solution.generate
            def observed_generate(prefixes,tokens):
                record=dict(prefixes=prefixes,tokens=tokens)
                generated_records.append(record)
                result=generate(prefixes,tokens)
                record['outputs']=result
                return result
            solution.generate=observed_generate
        return solution
    contest.load_solution=load
    if args.mode in ('bench','profile'):
        tool='benchmark_inference.py'if args.mode=='bench'else 'profile_inference.py'
        sys.argv=[tool,'--submission',args.entry,'--device','cuda:0','--output-root',str(args.out/'raw')]
        if args.mode=='bench':sys.argv+=['--warmup','3','--repeat','5','--measurement-timestamps']
        else:
            assert args.load
            sys.argv+=['--load',args.load,'--profile-tokens','8','--no-module-scopes','--trace','--measure-unprofiled']
        try:runpy.run_path(str(ROOT/'tools'/tool),run_name='__main__')
        finally:
            if args.mode=='bench':
                (args.out/'generated.json').write_text(json.dumps(generated_records,indent=2)+'\n')
        return
    import torch
    from diagnose_precision import capture,build_reports
    from check_qk_joint_rope import layout
    contest.configure_runtime()
    assert torch.version.hip and torch.cuda.is_available(),'Real HIP required'
    solution=load(ROOT/args.entry,ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
    loads=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    (args.out/'inputs.json').write_text(json.dumps(loads,indent=2)+'\n')
    records={};layouts=[];repro={};last_logits={};row=dict(status='running',loads=[])
    candidate=args.entry=='qk_joint_rope'
    reference=torch.load(args.out.parent/'numeric-A/capture.pt',map_location='cpu',weights_only=False)if candidate else None
    def last_output(_module,_inputs,output):
        last_logits['last']=output.logits[:,-1,:].detach().cpu().clone()
    solution.model.register_forward_hook(last_output)
    # Record actual Attention inputs in a diagnostic run only. No hook survives
    # into either timing worker, which is a separate process.
    for name,m in solution.model.named_modules():
        if type(m).__name__!='ProGenAttention' or name!='transformer.h.0.attn':continue
        original_attn=m._attn
        def observe(q,k,v,*a,_original=original_attn,**kw):
            layouts.append(dict(query=layout(q),key=layout(k),value=layout(v)))
            return _original(q,k,v,*a,**kw)
        m._attn=observe
    try:
        for case in loads:
            repro=dict(load=case['id'],prefixes=case['prefixes'],steps=case['new_tokens'],seed=torch.initial_seed())
            steps=int(case['new_tokens'])
            native=contest.validate_outputs(solution.generate(case['prefixes'],steps),int(case['batch_size']),steps)
            (args.out/'native-last.json').write_text(json.dumps(dict(reproduction=repro,outputs=native),indent=2)+'\n')
            free=capture(solution,case['prefixes'],steps)
            shared=capture(solution,case['prefixes'],steps,reference[str(case['id'])]['free']['tokens'])if candidate else None
            records[str(case['id'])]=dict(free=free,shared=shared)
            torch.save(records,args.out/'capture.pt')
            assert native==free['outputs'],'Captured/diagnostic-native generation mismatch'
            (args.out/'layouts.json').write_text(json.dumps(layouts,indent=2)+'\n')
            actual=free['outputs'];expected=case['reference_outputs']
            same=sum(x==y for a,b in zip(actual,expected)for x,y in zip(a,b))
            total=int(case['batch_size'])*steps
            firsts=[dict(sample=i,generated_position=next((j+1 for j,(x,y)in enumerate(zip(a,b))if x!=y),None))
                    for i,(a,b)in enumerate(zip(actual,expected))]
            row['loads'].append(dict(load=case['id'],same=same,total=total,first_public_divergences=firsts))
            (args.out/'result.json').write_text(json.dumps(row,indent=2)+'\n')
            if candidate:
                partial,first,details=build_reports(reference,records,[case],10,True)
                for name,value in [('comparison',partial),('first-divergence',first),('logits',details)]:
                    (args.out/(str(case['id'])+'-'+name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
                assert partial['all_exact'],'Full model Token mismatch'
            assert same==total,'Public Token mismatch'
        if candidate:
            report,first,details=build_reports(reference,records,loads,10,True)
            for name,value in [('comparison',report),('first-divergence',first),('logits',details)]:
                (args.out/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
            assert report['all_exact'],'Full model Token mismatch'
        row['status']='passed'
    except BaseException as exc:
        numerical=isinstance(exc,AssertionError)or 'Non-finite logits'in str(exc)
        row.update(status='NUMERICAL_FAILURE'if numerical else 'INCONCLUSIVE',error=repr(exc))
        torch.save(dict(reproduction=repro,records=records,layouts=layouts,last_logits=last_logits),args.out/'failure.pt')
        raise
    finally:(args.out/'result.json').write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':main()
