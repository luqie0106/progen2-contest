"""CPU route/cache, alias import, policy and boundary rejection checks."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]


def main():
    if importlib.util.find_spec('triton') is None:
        triton=types.ModuleType('triton');tl=types.ModuleType('triton.language')
        triton.jit=lambda fn:fn;tl.constexpr=object();triton.language=tl
        sys.modules.update({'triton':triton,'triton.language':tl})
    from load23_attention.solution import Solution as Attention
    from load23_joined.solution import Solution as Joined
    from long_kv_attention.solution import Solution as Original
    from attention_cap288.solution import fused_attention as short
    from fc_out_full.solution import Solution
    from load23_subset.solution import Solution as Subset
    from fc_out_full import fc_callable
    from load23_subset.config import REQUESTS
    assert REQUESTS==frozenset(((8,32,256),(4,32,512)))
    # Same import mechanism as public_test: operator identity must stay shared.
    spec=importlib.util.spec_from_file_location('cpu_contest_solution',ROOT/'fc_out_full/solution.py')
    alias=importlib.util.module_from_spec(spec);spec.loader.exec_module(alias)
    assert alias.FixedFCOut is fc_callable.FixedFCOut
    original_modules=[types.SimpleNamespace(weight=object(),bias=object(),forward=object()) for _ in range(27)]
    initial_fc=tuple(object() for _ in range(27))
    def setup(self):
        self.blocks=[types.SimpleNamespace(mlp=types.SimpleNamespace(fc_out=m)) for m in original_modules]
        self._joined_parts=[dict(fc_out=f) for f in initial_fc]
    with patch.object(Subset,'__init__',setup):
        created=Solution()
    assert created._original_fc_out==initial_fc
    assert all(b.mlp.fc_out is m and f.weight is m.weight and f.bias is m.bias for b,m,f in zip(created.blocks,original_modules,created._fixed_fc_out))
    assert all(p['fc_out'] is f for p,f in zip(created._joined_parts,initial_fc))
    obj=object.__new__(Solution)
    obj._original_fc_out=tuple(object() for _ in range(27))
    obj._fixed_fc_out=tuple(fc_callable.FixedFCOut('w','b') for _ in range(27))
    obj._joined_parts=[dict(fc_out=f) for f in obj._original_fc_out];obj._fc_out_enabled=None
    def allocate(self,batch,capacity):
        self._key=(batch,capacity)
        self._attention_fn=self.fused_attention if (batch,capacity)==(8,288) else short
    requests=[(1,32,256),(8,32,256),(8,33,255),(8,32,256),(4,32,512),(4,512,32),(4,32,512),
              (4,512,64),(4,32,544),(8,64,224),(8,32,256),(8,32,256)]
    with patch.object(Attention,'_allocate',allocate):
        for batch,prefix,generated in requests:
            previous=getattr(obj,'_load23_enabled',None);obj._specialization_tokens=generated
            g=object();obj._graph=g;obj._allocate(batch,prefix+generated)
            active=(batch,prefix,generated) in REQUESTS
            assert obj._load23_enabled==obj._fc_out_enabled==active
            assert obj._joined_projection.__func__ is (Joined._joined_projection if active else Original._joined_projection)
            assert all(p['fc_out'] is f for p,f in zip(obj._joined_parts,obj._fixed_fc_out if active else obj._original_fc_out))
            assert (getattr(obj._attention_fn,'__self__',None) is obj)==(active and batch==8)
            assert (obj._graph is None)==(previous is not None and active!=previous)
    with patch.object(Attention,'generate',return_value=['delegated']) as generate:
        assert obj.generate(['prefix'],256)==['delegated'] and obj._specialization_tokens==256
        generate.assert_called_once_with(['prefix'],256)
    with patch.object(fc_callable,'project',return_value=('y',('partial','finish'))) as project:
        f=fc_callable.FixedFCOut('w','b');assert f('x')=='y' and f.compiled==('partial','finish')
        project.assert_called_once_with('x','w','b')
    from fc_out_full.policy import summarize,ORDER
    def samples():
        return {str(i):{arm+n:[time]*5 for arm,time in (('A',1.),('B',.9 if i==1 else .97 if i==2 else 1.),
                       ('C',.8 if i==1 else .88 if i==2 else .999)) for n in ('1','2')} for i in range(4)}
    result=summarize(samples());assert result['decision']=='FULL_CANDIDATE_PASS_PENDING_MERGE_REVIEW'
    assert json.loads(json.dumps(result))==result
    bad=samples();bad['0']['C1']=[1.02]*5;bad['0']['C2']=[.99]*5
    assert summarize(bad)['decision']=='NO_GO_FULL_CANDIDATE','Mirror regression hidden by mean'
    bad=samples();bad['2']['C1']=bad['2']['C2']=[.97]*5
    assert summarize(bad)['decision']=='NO_GO_FULL_CANDIDATE','No incremental fc_out benefit accepted'
    from fc_out_full.run import validate_boundary
    shapes=[(4,32,512),(4,512,32),(4,32,512),(8,32,256),(8,33,255),(8,32,256)]
    def boundary(arm):
        rows=[]
        for i,(b,l,g) in enumerate(shapes):
            count=(3 if i<3 else 4) if arm=='A' else 3+i
            diag=dict(request=dict(batch=b,prefix=l,generated=g),mode='graph',capacity=l+g,capture_count=count,
                graph_present=True,replay_calls=g-1,counter=g,position=l+g-1,visible=l+g-1,all_kv_fp32=True,
                kv_pointers=list(range(54)) if i<3 else list(range(100,154)))
            rows.append(dict(batch=b,prefix=l,generated=g,outputs=['A'*g]*b,diagnostics=diag))
        return rows
    ref=boundary('A');validate_boundary(ref,'A',ref);validate_boundary(boundary('C'),'C',ref)
    for failure in ('cache','pointers','output'):
        bad=boundary('C')
        if failure=='cache':bad[1]['diagnostics']['capture_count']=bad[0]['diagnostics']['capture_count']
        if failure=='pointers':bad[1]['diagnostics']['kv_pointers']=list(range(1,55))
        if failure=='output':bad[1]['outputs'][0]='C'*32
        try:validate_boundary(bad,'C',ref)
        except ValueError:pass
        else:raise AssertionError('Invalid boundary evidence accepted: '+failure)
    print('FC_OUT_FULL_CPU_CHECK_PASS; routes/cache invalidation, alias imports and synthetic gates; GPU NOT_RUN')


if __name__=='__main__':main()
