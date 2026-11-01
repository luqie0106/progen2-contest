#!/usr/bin/env python3
"""Policy tests; optional real CPU tensors with a toy model, never DCU acceptance."""
import argparse
from contextlib import nullcontext
import copy
import importlib.util
from pathlib import Path
import sys
import types
import tempfile
from unittest.mock import patch

from full_step_graph_common import ORDER,summarize,check_progress

ROOT=Path(__file__).resolve().parents[1]


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid evidence accepted')


def policy():
    times={str(i):{s:[{'A':3.,'B':2.,'C':1.}[s[0]]]*5 for s in ORDER} for i in range(4)}
    assert summarize(times)['decision']=='PERFORMANCE_CANDIDATE'
    bad=copy.deepcopy(times);bad['0']['C2']=[2.1]*5
    assert summarize(bad)['decision']!='PERFORMANCE_CANDIDATE'
    bad=copy.deepcopy(times);bad['0']['C1'][0]=float('nan')
    rejected(lambda:summarize(bad))
    diag=dict(request=dict(batch=1,prefix=32,generated=256),mode='graph',capacity=288,
              replay_calls=255,counter=256,position=287,visible=287,all_kv_fp32=True,
              graph_present=True,kv_pointers=list(range(54)))
    check_progress(diag,'C',1,32,256)
    for key,value in [('counter',255),('position',286),('replay_calls',0),('graph_present',False),('all_kv_fp32',False)]:
        bad=dict(diag);bad[key]=value;rejected(lambda:check_progress(bad,'C',1,32,256))
    print('PASS: per-load policy and invalid device-progression evidence rejection')


def dynamic_loader_metadata():
    sys.path.insert(0,str(ROOT))
    import public_test
    from full_step_graph_worker import installed_metadata
    source='''class Parent:
    @property
    def metadata(self):
        return dict(kv_cache_optimization=False)

class Solution(Parent):
    def __init__(self, model_dir, tokenizer_path, device):
        pass

    @property
    def metadata(self):
        return dict(super().metadata, native=True)
'''
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);path=folder/'solution.py';path.write_text(source)
        canonical=types.ModuleType('mlp_block_dispatch.solution');exec(source,canonical.__dict__)
        old_path=list(sys.path)
        try:
            loaded=public_test.load_solution(folder,folder/'model',folder/'tokenizer.json','cpu')
            assert not isinstance(loaded,canonical.Solution)
            try:canonical.Solution.metadata.fget(loaded)
            except TypeError as exc:assert 'super(type, obj)' in str(exc)
            else:raise AssertionError('Did not reproduce original dynamic-class failure')
            with patch.dict(sys.modules,{'mlp_block_dispatch.solution':canonical}):
                assert installed_metadata(loaded,'A')==dict(kv_cache_optimization=False,native=True)
                class StaticSolution(canonical.Solution):
                    @property
                    def metadata(self):return dict(super().metadata,kv_cache_optimization=True)
                for side in ('B','C'):
                    actual=StaticSolution('model','tokenizer','cpu')
                    assert actual.metadata['kv_cache_optimization'] is True
                    assert installed_metadata(actual,side)==dict(kv_cache_optimization=False,native=True)
        finally:
            sys.path[:]=old_path
            if 'loaded' in locals():sys.modules.pop(type(loaded).__module__,None)
    print('PASS: actual public_test dynamic loader reproduces old super() failure; A/B/C installed metadata regression fixed')


def cpu_tensors():
    sys.path.insert(0,str(ROOT))
    import torch
    from torch import nn
    from torch.nn import functional as F
    from baseline.solution import Solution as Base
    # Isolate the new class from HIP-only production constructors. Its _step,
    # allocation, reset, generate and diagnostics run unchanged on CPU tensors.
    parent=types.ModuleType('mlp_block_dispatch.solution');parent.Solution=Base
    spec=importlib.util.spec_from_file_location('cpu_full_step_subject',ROOT/'full_step_graph/solution.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'mlp_block_dispatch.solution':parent}):spec.loader.exec_module(module)
    letters='ACDEFGHIKLMNPQRSTVWY'

    class Tokenizer:
        def encode(self,text):return types.SimpleNamespace(ids=[letters.index(c) for c in text])

    def rope(q,k,sin,cos,pos):
        s=sin.index_select(0,pos.view(1))[None,:,None,:]
        c=cos.index_select(0,pos.view(1))[None,:,None,:]
        def apply(x):
            a=x[...,:2];rot=torch.stack((-a[...,1::2],a[...,::2]),dim=-1).flatten(-2)
            return torch.cat((a*c+rot*s,x[...,2:]),dim=-1)
        return apply(q),apply(k)

    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.ln_1=nn.LayerNorm(8)
            self.attn=nn.Module();self.attn.qkv_proj=nn.Linear(8,24,bias=False)
            self.attn.out_proj=nn.Linear(8,8,bias=False);self.attn.resid_dropout=nn.Dropout(0)
            self.mlp=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,8))
            self._mlp_decode=self.mlp.forward

    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.transformer=nn.Module()
            self.transformer.wte=nn.Embedding(32,8);self.transformer.drop=nn.Dropout(0)
            self.transformer.ln_f=nn.LayerNorm(8);self.lm_head=nn.Linear(8,32)
            self.transformer.h=nn.ModuleList([Block(),Block()])
        def forward(self,input_ids,past_key_values=None,**kwargs):
            b,s=input_ids.shape;h=self.transformer.wte(input_ids);cache=[]
            offset=0 if past_key_values is None else past_key_values[0][0].shape[2]
            for layer,block in enumerate(self.transformer.h):
                x=block.ln_1(h);q,v,k=block.attn.qkv_proj(x).split(8,dim=-1)
                shape=(b,s,2,4)
                # Independent sequence-aware reference, dynamic KV and exact causal mask.
                positions=torch.arange(offset,offset+s)
                sin=subject.sin.index_select(0,positions)[None,:,None,:]
                cos=subject.cos.index_select(0,positions)[None,:,None,:]
                def rotate(t):
                    a=t[...,:2];r=torch.stack((-a[...,1::2],a[...,::2]),-1).flatten(-2)
                    return torch.cat((a*cos+r*sin,t[...,2:]),-1)
                q=rotate(q.view(shape)).transpose(1,2);k=rotate(k.view(shape)).transpose(1,2)
                v=v.view(shape).transpose(1,2)
                if past_key_values is not None:
                    k=torch.cat((past_key_values[layer][0],k),2)
                    v=torch.cat((past_key_values[layer][1],v),2)
                cache.append((k,v))
                mask=torch.arange(k.shape[2])[None,:]<=positions[:,None]
                out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=.5)
                out=out.transpose(1,2).contiguous().view(b,s,8)
                h=block.attn.out_proj(out)+block.mlp(x)+h
            return types.SimpleNamespace(logits=self.lm_head(self.transformer.ln_f(h)),past_key_values=cache)

    torch.manual_seed(47)
    model=Model().eval()
    subject=module.Solution.__new__(module.Solution)
    subject.device=torch.device('cpu');subject.model=model;subject.blocks=list(model.transformer.h)
    subject.width=8;subject.heads=2;subject.head_width=4;subject.max_len=32
    angles=torch.arange(32).float()[:,None].repeat(1,2)*.1
    subject.sin=angles.sin();subject.cos=angles.cos();subject.scales=[.5,.5]
    subject._key=None;subject._graph=None;subject._capture_count=0;subject._clean=True
    subject._last_logits=None;subject._decode_logits=None;subject._last_replays=0;subject._request=None
    subject._rope=rope;subject.tokenizer=Tokenizer();subject.allowed_ids=torch.arange(20)
    subject._output_chars=dict(enumerate(letters))

    def reference(prefixes,count):
        current=torch.tensor([subject.tokenizer.encode(p).ids for p in prefixes]);past=None;tokens=[]
        with torch.inference_mode(),subject._math():
            for _ in range(count):
                out=model(current,past_key_values=past)
                token=out.logits[:,-1,:20].argmax(-1)
                tokens.append(token);current=token[:,None];past=out.past_key_values
        return [''.join(letters[t] for t in row) for row in torch.stack(tokens,1).tolist()]

    def fake_capture():
        subject._capture_count+=1
        subject._graph=types.SimpleNamespace(replay=subject._step)
        subject._clear()
    subject._capture=fake_capture
    with patch.object(torch.cuda,'device',lambda *_:nullcontext()),patch.object(torch.cuda,'synchronize',lambda *_:None):
        for mode in ('eager','graph'):
            subject.decode_mode=mode;subject._key=None;subject._graph=None
            # Same shape A/B/A, batch switches, G1 and different prefix/G at equal capacity.
            for prefixes,count in [(['ACD'],5),(['EFG'],5),(['ACD'],5),(['AC'],6),(['ACD'],5),(['ACD']*4,5),
                                   (['ACD'],5),(['ACD'],1),(['AC'],6),(['ACD']*8,3)]:
                expected=reference(prefixes,count);actual=subject.generate(prefixes,count)
                assert actual==expected,(mode,prefixes,count,actual,expected)
                diag=subject.diagnostics()
                assert diag['counter']==count and diag['position']==len(prefixes[0])+count-1
            subject.generate(['ACD'],5)
            pointers=subject.diagnostics()['kv_pointers']
            subject.reset()
            with patch.object(subject,'_clear',wraps=subject._clear) as clear:
                assert subject.generate(['EFG'],5)==reference(['EFG'],5)
                assert clear.call_count==0,'Already-reset buffers cleared again inside generate'
            assert pointers==subject.diagnostics()['kv_pointers']
    print('PASS: CPU toy tensor forward vs dynamic-KV reference, reset/no-reset, A/B/A, B1/B4/B8, G1, equal-capacity shape changes')
    print('CPU graph replay is mocked; native MLP, Triton, HIP capture and DCU performance NOT_TESTED; Torch='+torch.__version__)


def evidence():
    from mlp_native_common import write,sha
    from mlp_integration_abccba import read
    from full_step_graph_common import CONFIG,ENTRIES,lifecycle
    from review_full_step_graph import review
    import json
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    def diag(side,b,l,g,captures):
        if side=='A':return None
        return dict(request=dict(batch=b,prefix=l,generated=g),mode='graph' if side=='C' else 'eager',
                    capacity=l+g,replay_calls=g-1 if side=='C' else 0,counter=g,position=l+g-1,
                    visible=l+g-1,all_kv_fp32=True,graph_present=side=='C',capture_count=captures,
                    kv_pointers=list(range(54)))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);stages=['tokens-'+s for s in ENTRIES]+ORDER
        write(root/'config.json',CONFIG);write(root/'cases.json',dict(loads=cases))
        write(root/'identity.json',{});write(root/'identity-after.json',{})
        write(root/'processes.json',[dict(stage=s,exit_code=0) for s in stages])
        for stage in stages:
            side=stage[-1] if stage.startswith('tokens-') else stage[0];folder=root/stage;folder.mkdir()
            write(folder/'environment-after.json',dict(torch='mock'))
            write(folder/'runtime.json',dict(entry=ENTRIES[side],plans=[{}]*54,assets={},tokenizer_sha256='mock',
                                            model_source_sha256='mock',model_config={},native={}))
            if stage.startswith('tokens-'):
                write(folder/'outputs.json',[dict(load=c['id'],outputs=c['reference_outputs'],
                    diagnostics=diag(side,c['batch_size'],c['prefix_tokens'],c['new_tokens'],i+1),
                    last_logits=[[0.]]) for i,c in enumerate(cases)])
                requests=lifecycle(cases)
                write(folder/'lifecycle.json',[dict(request=r,outputs=['A'*8]*r['batch'],
                    diagnostics=diag(side,r['batch'],r['length'],r['tokens'],[5,5,5,6,7][i])) for i,r in enumerate(requests)])
                if side=='C':write(folder/'kernel-check.json',dict(status='PASS',cases=[dict(batch=b,position=p,mode=m,bitwise=True)
                    for b in (1,4,8) for p in (0,31,287,575,1023) for m in ('eager','graph')]))
            else:
                records=[]
                for i,c in enumerate(cases):
                    for phase in ['reference']+['warmup']*3+['measured']*5:
                        records.append(dict(load=c['id'],phase=phase,outputs=c['reference_outputs'],
                            diagnostics=diag(side,c['batch_size'],c['prefix_tokens'],c['new_tokens'],i+1)))
                write(folder/'outputs.json',records)
                raw=folder/'raw'/'exact';raw.mkdir(parents=True)
                write(raw/'result.json',dict(status='completed',warmup_per_load=3,repeat_per_load=5,
                    loads=[dict(load_id=c['id'],runs=[dict(time_s={'A':3.,'B':2.,'C':1.}[side],
                        same=c['batch_size']*c['new_tokens'],total=c['batch_size']*c['new_tokens']) for _ in range(5)]) for c in cases]))
        assert review(root,False)['decision']=='PERFORMANCE_CANDIDATE'
        original=read(root/'C1','outputs.json');bad=copy.deepcopy(original)
        bad[4]['diagnostics']['capture_count']+=1;write(root/'C1'/'outputs.json',bad)
        rejected(lambda:review(root,False));write(root/'C1'/'outputs.json',original)
        bad=copy.deepcopy(original);row=bad[4]['outputs'][0];bad[4]['outputs'][0]=('A' if row[0]!='A' else 'C')+row[1:]
        write(root/'C1'/'outputs.json',bad);rejected(lambda:review(root,False))
        write(root/'C1'/'outputs.json',original)
        write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})
        assert review(root)['decision']=='PERFORMANCE_CANDIDATE'
        (root/'C1'/'outputs.json').write_text('[]');rejected(lambda:review(root))
    print('PASS: complete synthetic evidence and recapture/token-tampering/manifest rejection; hardware NOT_RUN')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-tensors',action='store_true');args=parser.parse_args()
    policy()
    dynamic_loader_metadata()
    evidence()
    if args.cpu_tensors:cpu_tensors()
