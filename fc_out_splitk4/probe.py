"""One fixed fc_out operator screen on all real layers/positions of Load2/3."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from fc_out_splitk4.policy import POLICY,ORDER,summarize
from linear_budget.policy import POSITIONS
from linear_budget.probe import sample_inputs,write,event_samples


def metadata(compiled,out,batch,role):
    record=dict(registers=getattr(compiled,'n_regs',None),spills=getattr(compiled,'n_spills',None))
    asm=getattr(compiled,'asm',{})
    for key,suffix in (('hsaco','.hsaco'),('amdgcn','.amdgcn')):
        value=asm.get(key)
        if key=='hsaco' and isinstance(value,str):
            if '\n' not in value and len(value)<4096 and Path(value).is_file():
                value=Path(value).read_bytes()
            else:
                record['hsaco_unavailable']='Compiler returned neither binary bytes nor an existing binary path'
                continue
        if isinstance(value,(bytes,str)):
            data=value if isinstance(value,bytes) else value.encode()
            name=f'b{batch}-{role}{suffix}'
            (out/name).write_bytes(data)
            record[key]=dict(file=name,sha256=hashlib.sha256(data).hexdigest())
    return record


def graph(torch,callables,inputs):
    def sweep():return [fn(x) for fn,x in zip(callables,inputs)]
    for _ in range(5):sweep()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):outputs=sweep()
    return g,outputs


def main(out):
    import json
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_dispatch_token_worker import seed
    from mlp_native_environment import environment,require_runtime
    from load23_scoped.solution import Solution
    from fc_out_splitk4.kernel import project
    seed(torch)
    env=environment(torch);require_runtime(torch,env)
    if not str(env['arch']).startswith('gfx936'):raise ValueError('Expected HIP gfx936')
    solution=Solution(ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json')
    raw=dict(policy=POLICY,numerical=[],sweeps=[],kernels={},reference_tokens_exact=False)
    write(out/'raw.json',raw)
    (out/'values').mkdir()
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'][1:3]
    held={};references={};candidate_values={};outputs=[]
    with torch.inference_mode():
        # Complete every numerical check before collecting any timed ABBA sweep.
        for case in cases:
            inputs,fc_calls,tokens=sample_inputs(solution,case,torch)
            if any(fn.__name__!='forward' or type(fn.__self__).__name__!='LinearPlan' for fn in fc_calls):
                raise ValueError('Expected current frozen native fc_out')
            outputs.append(dict(load=case['id'],outputs=tokens))
            write(out/'reference-outputs.json',outputs)
            weights=[b.mlp.fc_out.weight for b in solution.blocks]
            biases=[b.mlp.fc_out.bias for b in solution.blocks]
            held[case['id']]=(inputs,fc_calls,weights,biases)
            for position in POSITIONS[case['id']]:
                for layer in range(27):
                    x=inputs[position,'fc_out',layer]
                    refs=[fc_calls[layer](x) for _ in range(3)]
                    candidates=[];compiled=None
                    for _ in range(3):
                        y,compiled=project(x,weights[layer],biases[layer]);candidates.append(y)
                    finite=all(bool(torch.isfinite(t).all()) for t in (*refs,*candidates))
                    close=finite and all(torch.allclose(t,refs[0],atol=POLICY['atol'],rtol=POLICY['rtol']) for t in candidates)
                    repeat=all(torch.equal(candidates[0],t) for t in candidates[1:])
                    row=dict(load=case['id'],position=position,layer=layer,input_layout_exact=True,
                             shape=list(x.shape),stride=list(x.stride()),finite=finite,allclose=bool(close),
                             candidate_repeat_exact=repeat,native_repeat_exact=all(torch.equal(refs[0],t) for t in refs[1:]),
                             max_abs_error=max((t-refs[0]).abs().max().item() for t in candidates) if finite else None,
                             native_repeat_max_abs=max((t-refs[0]).abs().max().item() for t in refs[1:]) if finite else None)
                    raw['numerical'].append(row)
                    value_file='values/'+case['id']+f'-p{position}-l{layer}.pt'
                    torch.save(dict(native=[t.detach().cpu() for t in refs],
                                    candidate=[t.detach().cpu() for t in candidates]),out/value_file)
                    row['evidence_file']=value_file
                    row['evidence_sha256']=hashlib.sha256((out/value_file).read_bytes()).hexdigest()
                    batch=case['batch_size']
                    if str(batch) not in raw['kernels']:
                        raw['kernels'][str(batch)]={name:metadata(k,out,batch,name) for name,k in zip(('partial','finish'),compiled)}
                    write(out/'raw.json',raw)
                    if not (finite and close and repeat):raise ValueError('NUMERICAL_FAILURE: fixed fc_out gate')
                    references[case['id'],position,layer]=refs[0]
                    candidate_values[case['id'],position,layer]=candidates[0]
        raw['reference_tokens_exact']=True
        for case in cases:
            inputs,fc_calls,weights,biases=held[case['id']]
            for position in POSITIONS[case['id']]:
                xs=[inputs[position,'fc_out',l] for l in range(27)]
                funcs=[lambda x,l=l:project(x,weights[l],biases[l])[0] for l in range(27)]
                a,ao=graph(torch,fc_calls,xs);b,bo=graph(torch,funcs,xs)
                for _ in range(3):a.replay();b.replay()
                torch.cuda.synchronize()
                def validate():
                    native_ok=all(torch.allclose(t,references[case['id'],position,l],atol=POLICY['atol'],rtol=POLICY['rtol']) for l,t in enumerate(ao))
                    candidate_ok=all(torch.equal(t,candidate_values[case['id'],position,l]) for l,t in enumerate(bo))
                    if not (native_ok and candidate_ok):raise ValueError('NUMERICAL_FAILURE: captured fc_out Graph')
                validate()
                samples={stage:event_samples(torch,a if stage[0]=='A' else b) for stage in ORDER}
                validate()
                raw['sweeps'].append(dict(load=case['id'],position=position,layers=list(range(27)),
                    samples_ms=samples,graph_outputs_validated=True,
                    weight_bytes=sum(w.numel()*w.element_size() for w in weights),
                    scratch_bytes_per_layer=4*case['batch_size']*1536*4,
                    output_bytes_per_layer=case['batch_size']*1536*4))
                write(out/'raw.json',raw)
                print('SWEEP_COMPLETE',case['id'],position,flush=True)
    from linear_budget.runtime import identity
    write(out/'runtime.json',identity(solution,torch))
    report=summarize(raw);write(out/'report.json',report)
    print('DECISION',report['decision'],'candidate full Tokens/end-to-end NOT_RUN',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=False);main(args.out)
