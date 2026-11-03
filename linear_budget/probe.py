"""Real-input 27-layer rotation and streaming diagnostics; no inference edits."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from linear_budget.policy import POLICY,ROLES,POSITIONS


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False,default=str)+'\n')


def event_samples(torch,graph,prepare=None,validate=None):
    samples=[]
    for _ in range(20):
        if prepare: prepare()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();graph.replay();b.record();b.synchronize()
        samples.append(a.elapsed_time(b))
        if validate and not validate():raise ValueError('NUMERICAL_FAILURE: sampled Graph token')
    return samples


def measure(torch,fn):
    for _ in range(5):fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):fn()
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    return event_samples(torch,graph)


def sample_inputs(solution,case,torch):
    inputs={};state=dict(decode=False,position=None,selected=None)
    allocate=solution._allocate
    original_fc=[p['fc_out'] for p in solution._joined_parts]
    handles=[]
    def save(role,layer,x):
        if state['decode'] and state['position'] in POSITIONS[case['id']]:
            copied=x.clone()
            if copied.stride()!=x.stride():raise ValueError('Sampling changed operator input layout')
            inputs[(state['position'],role,layer)]=copied
    def observed_allocate(batch,capacity):
        allocate(batch,capacity);state['decode']=False
        selected=solution._joined_projection;state['selected']=selected
        def joined(layer,x):
            state['decode']=True
            if layer==0:state['position']=int(solution._position.item())
            save('joined',layer,x)
            return selected(layer,x)
        solution._joined_projection=joined
    solution._allocate=observed_allocate
    for layer,block in enumerate(solution.blocks):
        def pre(module,args,layer=layer):save('out_proj',layer,args[0])
        handles.append(block.attn.out_proj.register_forward_pre_hook(pre))
        def fc(x,layer=layer):
            save('fc_out',layer,x)
            return original_fc[layer](x)
        solution._joined_parts[layer]['fc_out']=fc
    try:
        solution.decode_mode='eager'
        result=solution.generate(case['prefixes'],case['new_tokens'])
        if result!=case['reference_outputs']:raise ValueError('NUMERICAL_FAILURE: sampled eager trajectory')
    finally:
        for h in handles:h.remove()
        for layer,fn in enumerate(original_fc):solution._joined_parts[layer]['fc_out']=fn
        solution._allocate=allocate
        if state['selected'] is not None:solution._joined_projection=state['selected']
    expected={(p,r,l) for p in POSITIONS[case['id']] for r in ROLES for l in range(27)}
    if set(inputs)!=expected:raise ValueError('Missing real-layer/position inputs')
    if any(not bool(torch.isfinite(x).all()) for x in inputs.values()):raise ValueError('Nonfinite sampled input')
    return inputs,original_fc,result


def main(out):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_dispatch_token_worker import seed
    from mlp_native_environment import environment,require_runtime
    from load23_scoped.solution import Solution
    seed(torch)
    before=environment(torch);require_runtime(torch,before)
    if not str(before['arch']).startswith('gfx936'):raise ValueError('Expected gfx936')
    solution=Solution(ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json')
    write(out/'environment-before.json',before)
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'][1:3]
    raw=dict(policy=POLICY,linear=[],steps=[],streaming=[],sampled_tokens_exact=False,graph_tokens_exact=False)
    sampled_outputs=[];graph_outputs=[];layouts=[]
    with torch.inference_mode():
        for case in cases:
            inputs,fc_calls,outputs=sample_inputs(solution,case,torch)
            sampled_outputs.append(dict(load=case['id'],outputs=outputs))
            write(out/'sampled-outputs.json',sampled_outputs)
            joined=solution._joined_projection
            from load23_joined.solution import Solution as Joined
            if joined.__func__ is not Joined._joined_projection:
                raise ValueError('Expected actual F168 projection for measured Load2/3')
            if any(fn.__name__!='forward' or type(fn.__self__).__name__!='LinearPlan' for fn in fc_calls):
                raise ValueError('Expected actual frozen native fc_out plans')
            calls=dict(joined=[lambda x,l=l:joined(l,x) for l in range(27)],
                       out_proj=[b.attn.out_proj for b in solution.blocks],fc_out=fc_calls)
            weights=dict(joined=solution._joined_weights,
                         out_proj=[b.attn.out_proj.weight for b in solution.blocks],
                         fc_out=[b.mlp.fc_out.weight for b in solution.blocks])
            byte_counts={r:sum(w.numel()*w.element_size() for w in ws) for r,ws in weights.items()}
            if any(w.dtype!=torch.float32 for ws in weights.values() for w in ws):raise ValueError('Non-FP32 weight')
            for position in POSITIONS[case['id']]:
                for role in ROLES:
                    for layer in range(27):
                        x=inputs[position,role,layer]
                        layouts.append(dict(load=case['id'],position=position,role=role,layer=layer,shape=list(x.shape),stride=list(x.stride())))
                for kind in (*ROLES,'interleaved'):
                    roles=ROLES if kind=='interleaved' else (kind,)
                    def sweep():
                        for layer in range(27):
                            for role in roles:calls[role][layer](inputs[position,role,layer])
                    samples=measure(torch,sweep)
                    raw['linear'].append(dict(load=case['id'],position=position,kind=kind,layers=list(range(27)),
                        weight_bytes=sum(byte_counts[r] for r in roles),sample_layout_exact=True,samples_ms=samples,
                        joined_callable=joined.__func__.__module__+'.'+joined.__func__.__qualname__))
                    write(out/'raw.json',raw)
            write(out/'input-layouts.json',layouts)
            del inputs
            # Restore actual Graph execution: observers were removed before any timing.
            solution.decode_mode='graph'
            outputs=solution.generate(case['prefixes'],case['new_tokens'])
            if outputs!=case['reference_outputs']:raise ValueError('NUMERICAL_FAILURE: actual Graph generation')
            graph_outputs.append(dict(load=case['id'],outputs=outputs))
            write(out/'graph-outputs.json',graph_outputs)
            for position in POSITIONS[case['id']]:
                counter=position-case['prefix_tokens']+1
                token=solution._tokens[:,counter-1:counter].clone()
                expected=solution._tokens[:,counter].clone()
                def prepare():
                    solution._position.fill_(position);solution._counter.fill_(counter)
                    solution._input.copy_(token);solution._visible.zero_();solution._visible[:position].fill_(True)
                def validate():return torch.equal(solution._tokens[:,counter],expected)
                samples=event_samples(torch,solution._graph,prepare,validate)
                raw['steps'].append(dict(load=case['id'],position=position,token_exact=True,samples_ms=samples,
                    scope='single real Graph replay stream elapsed span; not summed kernel busy time'))
                write(out/'raw.json',raw)
        raw['sampled_tokens_exact']=raw['graph_tokens_exact']=True
        # Large fixed buffers; this is achieved logical throughput, not HBM counters.
        import triton
        from linear_budget.kernel import read_reduce
        for size in POLICY['streaming_bytes']:
            n=size//4
            x=torch.ones(n,device=solution.device,dtype=torch.float32)
            y=torch.empty_like(x)
            samples=measure(torch,lambda:y.copy_(x))
            raw['streaming'].append(dict(kind='copy',size_bytes=size,samples_ms=samples,validated=bool(torch.equal(x,y))))
            partial=torch.empty(triton.cdiv(n,4096),device=solution.device,dtype=torch.float32)
            def read():read_reduce[(triton.cdiv(n,4096),)](x,partial,n,4096,num_warps=8)
            samples=measure(torch,read)
            raw['streaming'].append(dict(kind='read_reduce',size_bytes=size,samples_ms=samples,
                validated=bool(torch.all(partial==4096)),partial_output_bytes=partial.numel()*partial.element_size()))
            write(out/'raw.json',raw)
            del x,y,partial
    write(out/'environment-after.json',environment(torch))
    from linear_budget.runtime import identity
    write(out/'runtime.json',identity(solution,torch))
    print('PROBE_COMPLETE',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(exist_ok=False);main(args.out)
