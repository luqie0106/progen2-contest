"""Finite real-input native screening, independent confirmation, then MLP gate."""
import copy
import gc
import json
import statistics as S
import time
from mlp_native_common import MS, ROLES, compare, distribution, paired, sha, sources, write


def timed(torch, fn, repeats):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    for _ in range(repeats): result=fn()
    enqueue=(time.perf_counter_ns()-start)/1000/repeats
    torch.cuda.synchronize()
    elapsed=(time.perf_counter_ns()-start)/1000/repeats
    # Wall includes host calls, allocation, output lifetime and final completion.
    # Enqueue includes possible allocator/runtime waits, not pure CPU overhead.
    return dict(wall_us=elapsed,host_enqueue_us=enqueue)


def abba(torch, a, b, blocks, repeats):
    for fn in (a,b):
        for _ in range(5): fn()
    torch.cuda.synchronize()
    rows=[]
    for block in range(blocks):
        for variant in ('A','B','B','A'):
            rows.append(dict(block=block,variant=variant,
                             **timed(torch,a if variant=='A' else b,repeats)))
    return rows


def original_linear(torch, weight, bias):
    m=torch.nn.Linear(weight.shape[1],weight.shape[0],device=weight.device,dtype=torch.float32)
    m.weight=torch.nn.Parameter(weight,requires_grad=False)
    m.bias=torch.nn.Parameter(bias,requires_grad=False)
    return m.eval()


def screen(out, torch, solution, saved, weights, native):
    from mlp_native.runtime import make_linear
    inventory=[]; results=[]; shortlist={}
    # A problem is (role,M) with observed contiguous shape, not a synthetic matrix.
    for role in ROLES:
        for m in MS:
            print(f'PROBLEM {role} M={m}',flush=True)
            calls=[(key,c) for key,c in saved.items() if c['meta']['role']==role and c['meta']['M']==m]
            key,call=next((key,c) for key,c in calls if c['meta']['layer']==0)
            tensors=weights['0:'+role]
            w,b=[tensors[k].to('cuda:0') for k in ('weight','bias')]
            x=call['input'].to('cuda:0')
            original=original_linear(torch,w,b)
            query=native.LinearPlan(w,b,{})
            enumerated=sorted(set(query.enumerate(x)))
            # 8880 is deliberately excluded even if the backend reports support.
            candidates=[-1]+[i for i in enumerated if i>0 and i!=8880]
            inventory.append(dict(role=role,M=m,capture=key,default='torch.nn.Linear/current ATen',
                 default_solution_index='unknown; no claim of native default identity',
                 native_default=-1,enumerated=enumerated,candidates=candidates,
                 excluded=[i for i in enumerated if i<=0 or i==8880],
                 query='rocblas_gemm_ex_get_solutions',query_only_not_execution=True))
            write(out/'candidate-inventory.json',inventory)
            del query
            gpu_samples=[]
            for sample_key,sample in calls:
                layer=sample['meta']['layer']; wb=weights[f'{layer}:{role}']
                xx=sample['input'].to('cuda:0'); ww=wb['weight'].to('cuda:0'); bb=wb['bias'].to('cuda:0')
                probe=native.LinearPlan(ww,bb,{})
                reference=torch.nn.functional.linear(xx,ww,bb)
                gpu_samples.append((sample_key,xx,probe,reference))
            passing=[]
            for index in candidates:
                row=dict(role=role,M=m,index=index,capture=key,correctness=[])
                candidate=make_linear(original,{m:index},native)
                # Check actual tensors at all three layers and both M4 contexts.
                # The selected solution is shared by shape, not by layer weights.
                ok=True
                for sample_key,xx,probe,reference in gpu_samples:
                    try:
                        y=probe.run(xx,index); z=probe.run(xx,index)
                        comparison=compare(torch,reference,y)
                        comparison['repeat_bitwise_equal']=bool(torch.equal(y.view(torch.int32),z.view(torch.int32)))
                        comparison['repeat_comparison']=compare(torch,reference,z)
                        comparison['passed'] &= comparison['repeat_comparison']['passed']
                        row['correctness'].append(dict(capture=sample_key,**comparison))
                        ok &= comparison['passed']
                    except RuntimeError as exc:
                        if 'rocBLAS status ' not in str(exc): raise
                        row['correctness'].append(dict(capture=sample_key,passed=False,error=str(exc)))
                        ok=False
                    if not ok: break
                row['correctness_passed']=ok
                if ok:
                    row['pilot_raw']=abba(torch,lambda:original(x),lambda:candidate(x),4,8)
                    row['pilot']=paired(row['pilot_raw'])
                    passing.append(row)
                results.append(row)
                write(out/'operator-results.json',results)
                print(f'CANDIDATE {role} M={m} index={index} correctness={ok}',flush=True)
                del candidate
            # Exactly two bounded confirmations per problem, ranked by all pilot
            # means; no parameter search or fastest-single-sample selection.
            eligible=[r for r in passing if r['pilot']['A']['mean']>r['pilot']['B']['mean']
                      and r['pilot']['A']['median']>r['pilot']['B']['median']]
            eligible.sort(key=lambda r:r['pilot']['B']['mean']/r['pilot']['A']['mean'])
            winners=[]
            for row in eligible[:2]:
                candidate=make_linear(original,{m:row['index']},native)
                row['confirmation_raw']=abba(torch,lambda:original(x),lambda:candidate(x),8,16)
                row['confirmation']=paired(row['confirmation_raw'])
                if row['confirmation']['stable_positive']: winners.append(row)
                write(out/'operator-results.json',results)
                del candidate
            winners.sort(key=lambda r:r['confirmation']['B']['mean']/r['confirmation']['A']['mean'])
            shortlist[f'{role}:{m}']=[r['index'] for r in winners]
            del original,w,b,x,gpu_samples,probe,reference,xx,ww,bb
            gc.collect()
            print(f'CONFIRMED {role} M={m}: {shortlist[f"{role}:{m}"]}',flush=True)
    write(out/'gate1.json',dict(shortlist=shortlist,passed=any(shortlist.values()),
                              policy='correctness all saved contexts; pilot top2; independent 8-block ABBA'))
    return shortlist


def mlp_gate(out,torch,solution,saved,shortlist,native):
    from mlp_native.runtime import make_linear
    plans=[]
    for rank in range(2):
        plan={role:{str(m):-2 for m in MS} for role in ROLES}
        for role in ROLES:
            for m in MS:
                choices=shortlist[f'{role}:{m}']
                if choices: plan[role][str(m)]=choices[min(rank,len(choices)-1)]
        if plan not in plans:plans.append(plan)
    results=[]; passed=[]
    mlps=[m for m in solution.model.modules() if type(m).__name__=='ProGenMLP']
    for number,plan in enumerate(plans):
        record=dict(plan_id=number,plan=plan,cases=[],passed=True)
        for key,sample in saved.items():
            if sample['meta']['role']!='fc_in':continue
            layer=sample['meta']['layer']; m=sample['meta']['M']
            a=mlps[layer]; b=copy.copy(a); b._modules=dict(a._modules)
            x=sample['input'].to('cuda:0')
            changed=any(plan[r][str(m)]!=-2 for r in ROLES)
            for role in ROLES:
                if any(v!=-2 for v in plan[role].values()):
                    setattr(b,role,make_linear(getattr(a,role),plan[role],native))
            numerical=compare(torch,a(x),b(x))
            case=dict(capture=key,M=m,phase=sample['meta']['phase'],layer=layer,
                      numerical=numerical,changed=changed)
            if not numerical['passed']:
                record['cases'].append(case);record['passed']=False
                write(out/'mlp-results.json',results+[record])
                break
            case['raw']=abba(torch,lambda:a(x),lambda:b(x),8,16)
            case['comparison']=paired(case['raw'])
            # Every changed M must win on each saved layer/context. Untouched M
            # cannot hide a Python route overhead: require no >1% mean regression.
            good=case['comparison']['stable_positive'] if changed else (
                 case['comparison']['B']['mean']<=case['comparison']['A']['mean']*1.01)
            record['passed'] &= good
            # Separate component diagnostics. These do not add to MLP wall time.
            h=a.fc_in(x); g=a.act(h)
            parts={}
            for name,aa,bb in [('fc_in',lambda:a.fc_in(x),lambda:b.fc_in(x)),
                               ('gelu',lambda:a.act(h),lambda:b.act(h)),
                               ('fc_out',lambda:a.fc_out(g),lambda:b.fc_out(g))]:
                raw=abba(torch,aa,bb,4,16)
                parts[name]=dict(raw=raw,comparison=paired(raw))
            case['isolated_components']=parts
            # Same Python->C++/shape-routing bridge, default at::linear inside.
            # This is an overhead control, not a disjoint setup attribution.
            control=make_linear(a.fc_in,{m:-2},native)
            raw=abba(torch,lambda:a.fc_in(x),lambda:control(x),4,16)
            setup=[]
            for role,xx in [('fc_in',x),('fc_out',g)]:
                index=plan[role][str(m)]
                if index==-2:continue
                module=getattr(b,role)
                for _ in range(10):
                    torch.cuda.synchronize(); started=time.perf_counter_ns()
                    observed=module.plan.diagnose(xx,index)
                    outer=(time.perf_counter_ns()-started)/1000
                    torch.cuda.synchronize()
                    setup.append(dict(role=role,python_call_host_us=outer,**observed['timing']))
            case['native_setup_diagnostic']=dict(raw=setup,
                meaning='Separate instrumented host submission only; includes waits, not device duration; not additive to MLP wall')
            case['wrapper_setup_control']=dict(raw=raw,comparison=paired(raw),
                meaning='ATen via same bridge vs nn.Linear; not pure overhead or additive decomposition',
                native_setup='stream binding/output allocation/bias copy included in each GEMM and MLP sample')
            record['cases'].append(case)
            write(out/'mlp-results.json',results+[record])
            del b,x,h,g,control
        results.append(record)
        write(out/'mlp-results.json',results)
        if record['passed']:passed.append(record)
    gate=dict(passed=bool(passed),plan=passed[0]['plan'] if passed else None,sources=sources(),
              evidence_sha256={p:sha(out/p) for p in ('gate1.json','operator-results.json',
                               'candidate-inventory.json','mlp-results.json','capture.json',
                               'real-calls.pt','semantics.json','model-runtime.json')})
    write(out/'gate2.json',gate)
    return gate
