"""CPU observer cleanup and raw-statistics checks; no GPU substitute."""
import copy
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from linear_budget.policy import POLICY,POSITIONS,ROLES,stats,summarize


def main():
    import torch
    from linear_budget.probe import sample_inputs
    class Dummy:
        def __init__(self,fail=False):
            self.blocks=[type('Block',(),dict(attn=type('Attn',(),dict(out_proj=torch.nn.Identity()))()))() for _ in range(27)]
            self._joined_parts=[dict(fc_out=lambda x:x) for _ in range(27)]
            self._position=torch.tensor(0);self.fail=fail
        def project(self,layer,x):return x,x
        def _allocate(self,batch,capacity):self._joined_projection=self.project
        def generate(self,prefixes,count):
            self._allocate(8,288)
            for p in (32,159,286):
                self._position.fill_(p)
                for l in range(27):
                    x=torch.ones(8,1,4)
                    self._joined_projection(l,x);self.blocks[l].attn.out_proj(x);self._joined_parts[l]['fc_out'](x)
                    if self.fail:raise RuntimeError('intentional test failure')
            return ['synthetic']
    case=dict(id='load2_b8_l32_g256',prefixes=['synthetic'],new_tokens=256,reference_outputs=['synthetic'])
    for fail in (False,True):
        d=Dummy(fail);original=[p['fc_out'] for p in d._joined_parts]
        try:
            inputs,_,_=sample_inputs(d,case,torch)
            assert not fail and len(inputs)==243
        except RuntimeError:
            assert fail
        assert all(not b.attn.out_proj._forward_pre_hooks for b in d.blocks)
        assert [p['fc_out'] for p in d._joined_parts]==original
        assert d._allocate.__func__ is Dummy._allocate
        assert d._joined_projection.__func__ is Dummy.project
    raw=dict(policy=POLICY,sampled_tokens_exact=True,graph_tokens_exact=True,linear=[],steps=[],streaming=[])
    benchmark=dict(status='completed',warmup_per_load=3,repeat_per_load=5,loads=[])
    for name,ps in POSITIONS.items():
        benchmark['loads'].append(dict(load_id=name,new_tokens=256 if 'load2' in name else 512,
            runs=[dict(time_s=1.,exact_match=True,same=10,total=10,compile=dict(new_backend_invocations=0)) for _ in range(5)]))
        for p in ps:
            raw['steps'].append(dict(load=name,position=p,token_exact=True,samples_ms=[2.]*20))
            for role in (*ROLES,'interleaved'):
                raw['linear'].append(dict(load=name,position=p,kind=role,layers=list(range(27)),
                    sample_layout_exact=True,weight_bytes=3_000_000_000 if role=='interleaved' else 1_000_000_000,samples_ms=[1.]*20))
    for n in POLICY['streaming_bytes']:
        for kind in ('copy','read_reduce'):raw['streaming'].append(dict(kind=kind,size_bytes=n,samples_ms=[1.]*20,validated=True))
    result=summarize(raw,benchmark)
    import json
    assert json.loads(json.dumps(result))==result
    assert result['loads'][0]['required_speedup']==2.5
    assert result['physical_hbm_bytes'] is None and result['merge']=='NOT_REQUESTED'
    for mutation in ('missing_layer','bad_token','bad_time','duplicate_stream'):
        bad=copy.deepcopy(raw)
        if mutation=='missing_layer':bad['linear'][0]['layers'].pop()
        if mutation=='bad_token':bad['steps'][0]['token_exact']=False
        if mutation=='bad_time':bad['linear'][0]['samples_ms'][0]=float('nan')
        if mutation=='duplicate_stream':bad['streaming'][0]=copy.deepcopy(bad['streaming'][1])
        try:summarize(bad,benchmark)
        except ValueError:pass
        else:raise AssertionError('Invalid diagnostic accepted: '+mutation)
    print('LINEAR_BUDGET_CPU_CHECK_PASS; observer cleanup and synthetic-statistics only; GPU NOT_RUN')


if __name__=='__main__':main()
