#!/usr/bin/env python3
"""Actual kernel AST simulation or strict HIP bitwise gate; retain failures."""
import argparse
import ast
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from check_rope_fp32_fused import Pointer, CPULanguage, cases as historical_cases, compare
from check_attention_rope_layout import simulator as old_simulator
from check_rope_cache import upstream_attention, capture_forward
from rope_expanded.core import ExpandedRopeTables
from qk_joint_rope.core import validate, install_joint_grouped
from qkv_fp32_optimized.core import install_grouped_full_head
from attention_core.core import install_sdpa
from rope_fusion_artifacts import save_compiled


def simulator():
    class Language(CPULanguage):
        region = 0
        def program_id(self, axis):
            return self.program if axis == 0 else self.region
    language = Language()
    namespace = {'tl': language}
    for file, name in [('attention_rope_layout/kernel.py', '_rotary_kernel'),
                       ('qk_joint_rope/kernel.py', '_qk_joint_rotary_kernel')]:
        tree = ast.parse((ROOT/file).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        fn.decorator_list = []
        assert next(a for a in fn.args.args if a.arg == 'OFFSET').annotation is None
        exec(compile(ast.Module(body=[fn], type_ignores=[]), file, 'exec'), namespace)
    def apply(query, key, sin, cos, offset):
        out_k, out_q = torch.empty(key.shape), torch.empty(query.shape)
        for region in (0, 1):
            language.region = region
            for program in range((max(query.numel(), key.numel()) + 255)//256):
                language.program = program
                namespace['_qk_joint_rotary_kernel'](
                    Pointer(key), Pointer(query), Pointer(sin), Pointer(cos), Pointer(out_k), Pointer(out_q),
                    *key.stride(), *query.stride(), *sin.stride(), *cos.stride(),
                    key.shape[0], key.shape[1], key.shape[2], key.shape[3],
                    query.shape[2], query.shape[3], sin.shape[1], offset, 256)
        return (out_q, out_k), None
    return apply


def layout(t):
    return dict(shape=list(t.shape), stride=list(t.stride()), offset=t.storage_offset(),
                dtype=str(t.dtype), device=str(t.device))


def input_record(q, k, pair, offset):
    # Full backing storages plus view metadata make noncontiguous inputs replayable.
    tensors = dict(query=q, key=k, sin=pair[0], cos=pair[1])
    return dict(offset=offset, layouts={n:layout(t) for n,t in tensors.items()},
                storages={n:torch.as_strided(t, (t.untyped_storage().nbytes()//4,), (1,), 0)
                          .detach().cpu().clone() for n,t in tensors.items()})


def cases(device):
    # Actual grouped [B,S,3E] storage: Q offset 0; K offset 2E, no contiguous copy.
    for b,s,off in [(1,32,0),(8,32,0),(1,1,32),(8,1,159),(4,512,0),
                    (8,1,1023),(1,5,1019)]:
        x = torch.randn(b,s,4608,device=device)
        q,v,k = [t.view(b,s,16,96) for t in x.split(1536,-1)]
        pair = ExpandedRopeTables([(48,device)],1024).fixed_pos_embedding(q[...,:48],seq_len=off+s)
        q[...,-1] = -0.0
        yield f'grouped-{b}-{s}-{off}',q,k,pair,off
    # Continuous and independent strided Q/K, differing heads/widths, odd tails,
    # zero-stride broadcast, permuted axes, irregular launch masks, full rotation.
    for b,s,hq,hk,wq,wk,r in [(1,3,3,1,9,7,2),(8,5,4,2,17,12,8),
                               (1,1,16,8,96,96,96),(8,1,16,4,96,96,48)]:
        pair=ExpandedRopeTables([(r,device)],64).fixed_pos_embedding(
            torch.empty(b,s,hq,r,device=device),seq_len=s+9)
        for mode in ('contiguous','strided','broadcast','permuted'):
            def make(h,w):
                if mode=='contiguous': return torch.randn(b,s,h,w,device=device)
                if mode=='strided': return torch.randn(b+1,s,h,2*w+3,device=device)[1:,:,:,1:1+2*w:2]
                if mode=='broadcast': return torch.randn(1,s,1,w,device=device).expand(b,s,h,w)
                return torch.randn(s,b,h,w,device=device).permute(1,0,2,3)
            yield f'{mode}-{b}-{s}-{hq}-{hk}-{r}',make(hq,wq),make(hk,wk),pair,9
    # Reuse historical cancellation, signed zero, subnormal and strided-table inputs.
    for name,k,pair,off in historical_cases(device):
        yield 'historical-'+name,k.clone(),k,pair,off


def forward_check(output):
    attention,_=upstream_attention()
    apply=simulator(); old=old_simulator(); count=0
    for b in (1,8):
        cfg=SimpleNamespace(max_position_embeddings=64,attn_pdrop=0.,resid_pdrop=0.,
                            hidden_size=128,num_attention_heads=16,rotary_dim=4)
        a=attention(cfg).eval(); c=copy.deepcopy(a)
        install_grouped_full_head(torch.nn.ModuleList([a]),attention,64)
        install_joint_grouped(torch.nn.ModuleList([c]),attention,64)
        a.forward.__func__.__globals__['apply_full_head']=lambda x,p,offset=0:old(x,*p,offset)[0]
        c.forward.__func__.__globals__['apply_joint']=lambda q,k,p,offset=0:apply(q,k,*p,offset)[0]
        for m in (a,c): install_sdpa(torch.nn.ModuleList([m]),attention)
        pa=pc=None
        for s in (5,1,1,2):
            hidden=torch.randn(b,s,128)
            aa=capture_forward(a,hidden,pa); cc=capture_forward(c,hidden,pc)
            torch.save(dict(hidden=hidden,past_a=pa,past_b=pc,reference=aa,actual=cc),output/'forward-last.pt')
            for label in aa:
                for x,y in zip(aa[label],cc[label]):
                    assert torch.equal(x.contiguous().view(torch.int32),y.contiguous().view(torch.int32)),label
            pa,pc=aa['present'],cc['present'];count+=1
    return count


def rejection_check():
    q=torch.zeros(1,1,2,8); k=q.clone(); pair=(torch.ones(16,4),torch.ones(16,4))
    bad=[(q.double(),k,pair,0),(q,k,(pair[0],pair[1][:,:2]),0),
         (q,k,pair,-1),(q,k,pair,16),(q,k,pair,0.5),
         (q,k.expand(2,1,2,8),pair,0),(q,k,(pair[0][:,:3],pair[1][:,:3]),0)]
    for args in bad:
        try: validate(*args)
        except (ValueError,TypeError): pass
        else: raise AssertionError('Invalid input accepted')
    from check_rope_fp32_fused_mlp import Checks
    from qk_joint_rope.solution import Solution
    for mode in ('0','1'):
        with Checks().constructor(),patch.dict('os.environ',PROGEN_QK_JOINT_ROPE=mode):
            solution=Solution('unused','unused','cpu')
            assert solution.metadata['qk_joint_rope']==(mode=='1')
            assert solution.metadata['grouped_modules']==2
            assert solution.metadata['attention_backend']=='sdpa-math'
            for m in solution.model.modules():
                if type(m).__name__=='ProGenAttention':
                    inner=m.forward.__func__.__kwdefaults__['_forward'].__func__
                    assert ('apply_joint'in inner.__code__.co_names)==(mode=='1')
    return len(bad)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(20261101)
    report=dict(status='running',seed=20261101,device=args.device,torch=torch.__version__,hip=torch.version.hip,
                purpose='CPU AST simulation, not DCU proof' if args.device=='cpu' else 'HIP independent bitwise gate',cases=[])
    def save(): (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        if args.device=='cpu': apply=simulator();old=old_simulator()
        else:
            assert torch.version.hip and torch.cuda.is_available(),'Real HIP required'
            from qk_joint_rope.kernel import launch_joint
            from attention_rope_layout.kernel import launch_rotary
            apply=launch_joint;old=launch_rotary
        with torch.inference_mode():
            for name,q,k,pair,offset in cases(args.device):
                row=dict(name=name,query=layout(q),key=layout(k),tables=[layout(t)for t in pair],offset=offset)
                report['cases'].append(row);save()
                evidence=input_record(q,k,pair,offset)
                torch.save(evidence,args.output/'input-last.pt')
                actual=None;expected=None
                try:
                    validate(q,k,pair,offset)
                    expected_k,compiled_k=old(k,*pair,offset)
                    expected_q,compiled_q=old(q,*pair,offset)
                    expected=(expected_q,expected_k)
                    (actual,compiled)=apply(q,k,*pair,offset)
                    row['comparison']=[compare(x,y)for x,y in zip(expected,actual)]
                    if compiled is not None:
                        save_compiled(compiled,args.output/name)
                        save_compiled(compiled_k,args.output/name/'control-key')
                        save_compiled(compiled_q,args.output/name/'control-query')
                        resources={label:{field:getattr(kernel,field,None)for field in ['n_regs','n_spills','n_max_threads']}
                                   for label,kernel in [('joint',compiled),('control_key',compiled_k),('control_query',compiled_q)]}
                        (args.output/name/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
                    for x,y,source in zip(expected,actual,(q,k)):
                        assert y.stride()==x.stride() and y.storage_offset()==0
                        assert all(y.untyped_storage().data_ptr()!=t.untyped_storage().data_ptr()for t in (q,k,*pair))
                    assert actual[0].untyped_storage().data_ptr()!=actual[1].untyped_storage().data_ptr()
                    for _ in range(2):
                        again,_=apply(q,k,*pair,offset)
                        assert all(compare(x,y)['bitwise_equal']for x,y in zip(actual,again))
                    assert all(r['bitwise_equal']for r in row['comparison']),name
                    for source,y in zip((q,k),actual):
                        r=pair[0].shape[1]
                        assert torch.equal(source[...,r:].contiguous().view(torch.int32),
                                           y[...,r:].contiguous().view(torch.int32)),'tail'
                    for n,t in dict(query=q,key=k,sin=pair[0],cos=pair[1]).items():
                        raw=torch.as_strided(t,(t.untyped_storage().nbytes()//4,),(1,),0).detach().cpu()
                        assert torch.equal(raw.view(torch.int32),evidence['storages'][n].view(torch.int32)),f'{n} mutated'
                    row.update(candidate_runs=3,inputs_unchanged=True,tail_bitwise_equal=True,
                               outputs_independent=True)
                except BaseException:
                    torch.save(dict(input=evidence,reference=expected,actual=actual),args.output/'failure.pt')
                    raise
                row['passed']=True;save()
        report['cpu_forward_cases']=forward_check(args.output)
        report['rejection_cases']=rejection_check()
        report['status']='passed';save()
    except BaseException as exc:
        numerical=isinstance(exc,AssertionError)and bool(report['cases'])
        report.update(status='NUMERICAL_FAILURE' if numerical else 'INCONCLUSIVE',error=repr(exc));save();raise
    print(json.dumps(dict(status=report['status'],kernel_cases=len(report['cases']),
                         cpu_forward_cases=report['cpu_forward_cases'],scope=report['purpose'])))


if __name__=='__main__': main()
