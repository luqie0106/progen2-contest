#!/usr/bin/env python3
"""Real-DCU operator gate -> dynamic-position Graph gate -> local timing. Stop on failure."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from decode_attention_common import FIXTURES, SCALE, Stop, bind_run_cache, legacy_cases, metrics, reduction, write


def make_inputs(torch, b, n, fixture):
    q=torch.empty((b,1,16,96),device='cuda').permute(0,2,1,3)
    k=torch.empty((b,16,n,96),device='cuda'); v=torch.empty_like(k)
    generator=torch.Generator(device='cuda').manual_seed(20261102 if fixture==FIXTURES[1] else 20261101)
    for t in (q,k,v):
        t.copy_(torch.randn(t.shape,device='cuda',generator=generator))
    if fixture=='zero_qk': q.zero_(); k.zero_()
    elif fixture=='near_uniform': q.mul_(1e-4).add_(0.1); k.mul_(1e-4).add_(0.1)
    elif fixture=='large_logits': q.mul_(8); k.mul_(8)
    return q,k,v


def run(out):
    bind_run_cache(out)
    from cross_module_gemm_worker import runtime
    torch,_,env=runtime(out)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn import functional as F
    from graph_decode_attention.runtime import attention, load_kernel
    from mlp_native_common import sha
    native=load_kernel()
    write(out/'kernel-runtime.json',dict(path=native.__file__,sha256=sha(native.__file__),scale=SCALE))
    rows=[]
    def reference(q,k,v,mask):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask.view(1,1,1,-1),
                                               dropout_p=0.0,is_causal=False,scale=SCALE)
    def record(label,q,k,v,mask,pos,expected,actual,again,unchanged):
        result=metrics(torch,actual,expected)
        result.update(label=label,repeat_equal=torch.equal(actual.view(torch.int32),again.view(torch.int32)),
                      inputs_unchanged=unchanged,shape_dtype_layout=actual.shape==expected.shape and
                      actual.dtype==expected.dtype==torch.float32 and actual.stride()==expected.stride(),
                      q_stride=list(q.stride()),k_stride=list(k.stride()),v_stride=list(v.stride()),
                      q_offset=q.storage_offset(),valid_length=int(pos)+1)
        result['passed']=all(result[k] for k in ('passed','repeat_equal','inputs_unchanged','shape_dtype_layout'))
        path=out/('output-%03d.pt'%len(rows))
        torch.save(dict(reference=expected.cpu(),output=actual.cpu(),repeat=again.cpu()),path)
        result['raw']=path.name
        rows.append(result);write(out/'numerical.json',rows)
        if not result['passed']:
            torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),mask=mask.cpu(),position=pos.cpu(),
                            reference=expected.cpu(),output=actual.cpu(),repeat=again.cpu()),out/'failure.pt')
            raise Stop('NUMERICAL_FAILURE',str(label))
        print('NUMERIC_PASS',len(rows),label,'max_abs',result['max_abs'],flush=True)
    def bits_same(a,b): return torch.equal(a.view(torch.int32),b.view(torch.int32))
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        # Exactly the 125 old Decode fixture inputs; no old candidate rerun, no prefill replacement.
        for b,n,fixture in legacy_cases():
            q,k,v=make_inputs(torch,b,n,fixture)
            mask=torch.ones(n,device='cuda',dtype=torch.bool)
            pos=torch.tensor(n-1,device='cuda',dtype=torch.long)
            before=[t.clone() for t in (q,k,v)]
            expected=reference(q,k,v,mask)
            a=torch.full_like(expected,float('nan'));r=torch.full_like(a,float('nan'))
            attention(native,q,k,v,mask,pos,SCALE,a); attention(native,q,k,v,mask,pos,SCALE,r)
            torch.cuda.synchronize()
            record(dict(kind='legacy-decode',batch=b,capacity=n,fixture=fixture),q,k,v,mask,pos,expected,a,r,
                   all(bits_same(x,y) for x,y in zip((q,k,v),before)))
        # Fixed capacity, packed Q offsets/strides, holes and poisoned invalid KV.
        for b in (1,4,8):
            q0,k0,v0=make_inputs(torch,b,576,'gaussian_20261101')
            packed=torch.zeros((b,1,7*1536),device='cuda')
            q=packed[...,96:96+1536].view(b,1,16,96).transpose(1,2);q.copy_(q0)
            for length in (1,33,255,513,575,576):
                for holes in (False,True):
                    mask=torch.arange(576,device='cuda')<length
                    if holes: mask[1::7]=False
                    pos=torch.tensor(length-1,device='cuda',dtype=torch.long)
                    valid=mask.view(1,1,-1,1)
                    rk=torch.where(valid,k0,0);rv=torch.where(valid,v0,0)
                    k=torch.where(valid,k0,float('nan'));v=torch.where(valid,v0,float('nan'))
                    before=[t.clone() for t in (q,k,v)]
                    expected=reference(q,rk,rv,mask)
                    a=torch.full_like(expected,float('nan'));r=torch.full_like(a,float('nan'))
                    attention(native,q,k,v,mask,pos,SCALE,a);attention(native,q,k,v,mask,pos,SCALE,r)
                    record(dict(kind='fixed-capacity-poison',batch=b,capacity=576,length=length,holes=holes),
                           q,k,v,mask,pos,expected,a,r,all(bits_same(x,y) for x,y in zip((q,k,v),before)))
        write(out/'numeric-pass.json',dict(passed=True,cases=len(rows),expected=161))
        # Same graph, device scalar/mask updates, shrinking/growing length, fresh data per request.
        graph_rows=[]
        for b,cap in ((1,288),(8,288),(4,544),(4,576)):
            q,k,v=make_inputs(torch,b,cap,'gaussian_20261101')
            mask=torch.ones(cap,device='cuda',dtype=torch.bool)
            pos=torch.tensor(31,device='cuda',dtype=torch.long)
            output=torch.empty_like(q, memory_format=torch.contiguous_format)
            attention(native,q,k,v,mask,pos,SCALE,output);torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):attention(native,q,k,v,mask,pos,SCALE,output)
                torch.cuda.synchronize()
            except Exception as exc: raise Stop('GRAPH_INCOMPATIBLE','operator capture: '+str(exc)) from exc
            pointers=[t.data_ptr() for t in (q,k,v,mask,pos,output)]
            for ordinal,length in enumerate((1,32,cap//2,cap-1,cap,32)):
                fresh=make_inputs(torch,b,cap,'gaussian_20261102' if ordinal%2 else 'gaussian_20261101')
                q.copy_(fresh[0]);mask.copy_(torch.arange(cap,device='cuda')<length)
                if ordinal%2:mask[1::7]=False
                pos.fill_(length-1); valid=mask.view(1,1,-1,1)
                rk=torch.where(valid,fresh[1],0);rv=torch.where(valid,fresh[2],0)
                k.copy_(torch.where(valid,fresh[1],float('nan')));v.copy_(torch.where(valid,fresh[2],float('nan')))
                before=[t.clone() for t in (q,k,v)]
                expected=reference(q,rk,rv,mask)
                try:
                    graph.replay();a=output.clone();graph.replay();r=output.clone();torch.cuda.synchronize()
                except Exception as exc: raise Stop('GRAPH_INCOMPATIBLE','operator replay: '+str(exc)) from exc
                record(dict(kind='graph-replay',batch=b,capacity=cap,request=ordinal,length=length),
                       q,k,v,mask,pos,expected,a,r,all(bits_same(x,y) for x,y in zip((q,k,v),before)))
                stable=pointers==[t.data_ptr() for t in (q,k,v,mask,pos,output)]
                if not stable:raise Stop('GRAPH_INCOMPATIBLE','Buffer addresses changed')
                graph_rows.append(dict(batch=b,capacity=cap,length=length,stable_pointers=stable))
                write(out/'graph.json',graph_rows)
        # Total attention-chain time: both paths preallocated through capture; Graph replay timed.
        timings=[]
        for b in (1,4,8):
            for n in (33,544):
                q,k,v=make_inputs(torch,b,n,'gaussian_20261101')
                mask=torch.ones(n,device='cuda',dtype=torch.bool);pos=torch.tensor(n-1,device='cuda')
                output=torch.empty_like(q,memory_format=torch.contiguous_format)
                call={'A':lambda:reference(q,k,v,mask),
                      'B':lambda:attention(native,q,k,v,mask,pos,SCALE,output)}
                graphs={};retained={}
                for side in ('A','B'):
                    call[side]();torch.cuda.synchronize()
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):retained[side]=call[side]()
                    graphs[side]=g
                    for _ in range(10):g.replay()
                torch.cuda.synchronize()
                samples={'A':[],'B':[]}
                wall={'A':[],'B':[]}
                for side in ('A','B','B','A'):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();begin=time.perf_counter();start.record()
                    for _ in range(100):graphs[side].replay()
                    end.record();end.synchronize()
                    samples[side].append(start.elapsed_time(end)*1000/100)
                    wall[side].append((time.perf_counter()-begin)*1e6/100)
                row=dict(batch=b,kv=n,device_us=samples,synchronized_wall_us=wall,
                         reduction_percent=reduction(samples['A'],samples['B']))
                timings.append(row);write(out/'local-timings.json',timings)
                if row['reduction_percent']<=-1:
                    raise Stop('NO_GAIN','Local attention regression >=1%: '+str(row))
        if sum(r['reduction_percent'] for r in timings)/len(timings)<=0:
            raise Stop('NO_GAIN','Mean local attention reduction <=0%')
        # Two one-call traces avoid correlation/attribution guesses. Not timing evidence.
        from torch.profiler import profile, ProfilerActivity
        b,n=4,544
        q,k,v=make_inputs(torch,b,n,'gaussian_20261101')
        mask=torch.ones(n,device='cuda',dtype=torch.bool);pos=torch.tensor(n-1,device='cuda')
        output=torch.empty_like(q,memory_format=torch.contiguous_format)
        call={'A':lambda:reference(q,k,v,mask),
              'B':lambda:attention(native,q,k,v,mask,pos,SCALE,output)}
        counts={}
        for side in ('A','B'):
            call[side]();torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                call[side]();torch.cuda.synchronize()
            trace=out/('kernel-count-'+side+'.trace.json');prof.export_chrome_trace(str(trace))
            events=json.loads(trace.read_text())['traceEvents']
            kernels=[e for e in events if e.get('cat')=='kernel' and e.get('ph')=='X']
            counts[side]=dict(count=len(kernels),events=kernels,
                              status='available' if kernels else 'unavailable')
        write(out/'kernel-count.json',dict(batch=b,kv=n,sides=counts,
                    extra_global_score_bytes=0,extra_input_copy_bytes=0,
                    candidate_shared_bytes=4*(96+1024+256),dram_bytes='NOT_MEASURED; no hardware counters'))
        write(out/'status.json',dict(passed=True,numeric_cases=161,graph_requests=24,local_shapes=6))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:run(args.out)
    except BaseException as exc:
        import traceback
        write(args.out/'status.json',dict(passed=False,decision=getattr(exc,'decision','NOT_TESTED'),
                                        error=str(exc),traceback=traceback.format_exc()))
        raise
