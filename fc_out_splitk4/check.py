"""CPU contract/coverage and fixed-policy failure checks, not GPU validation."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fc_out_splitk4.policy import POLICY,ORDER,summarize
from linear_budget.policy import POSITIONS


def main():
    # Every original K element belongs to one partition, and every partial
    # output has exactly one writer, including masked padded M rows.
    ks=[s*1536+b*64+k for s in range(4) for b in range(24) for k in range(64)]
    assert sorted(ks)==list(range(6144)) and len(set(ks))==6144
    for m in (4,8):
        writes=[(s*m+r)*1536+n*64+c for s in range(4) for n in range(24) for r in range(16) if r<m for c in range(64)]
        assert len(writes)==len(set(writes))==4*m*1536 and sorted(writes)==list(range(4*m*1536))
    import torch
    if importlib.util.find_spec('triton') is None:
        triton=types.ModuleType('triton');tl=types.ModuleType('triton.language')
        triton.jit=lambda fn:fn;triton.cdiv=lambda a,b:(a+b-1)//b;tl.constexpr=object()
        triton.language=tl;sys.modules.update({'triton':triton,'triton.language':tl})
    from fc_out_splitk4 import kernel
    class Launch:
        def __init__(self):self.calls=[]
        def __getitem__(self,grid):
            def launch(*a,**kw):self.calls.append((grid,a,kw));return 'compiled'
            return launch
    def tensor(shape,device='cuda:0'):
        return types.SimpleNamespace(shape=shape,device=device,dtype=torch.float32,is_cuda=True,is_contiguous=lambda:True)
    for m in (4,8):
        x,w,b=tensor((m,1,6144)),tensor((1536,6144)),tensor((1536,))
        partial,finish=Launch(),Launch()
        with torch.inference_mode(),patch.object(kernel,'_partial',partial),patch.object(kernel,'_finish',finish),patch.object(torch,'empty',side_effect=lambda shape,**kw:tensor(shape)):
            y,_=kernel.project(x,w,b)
        assert y.shape==(m,1,1536)
        assert partial.calls[0][0]==(24,4) and finish.calls[0][0]==((m*1536+255)//256,)
        assert partial.calls[0][1][2].shape==(4,m,1536)
        assert partial.calls[0][2]['enable_fp_fusion'] is False
    with torch.inference_mode():
        for x in (tensor((1,1,6144)),tensor((8,6144)),tensor((8,1,1536))):
            try:kernel.project(x,w,b)
            except ValueError:pass
            else:raise AssertionError('Unsupported contract accepted')
    raw=dict(policy=POLICY,reference_tokens_exact=True,numerical=[],sweeps=[],kernels={str(m):dict(partial={},finish={}) for m in (4,8)})
    for name,ps in POSITIONS.items():
        for p in ps:
            for l in range(27):raw['numerical'].append(dict(load=name,position=p,layer=l,finite=True,allclose=True,candidate_repeat_exact=True,input_layout_exact=True))
            raw['sweeps'].append(dict(load=name,position=p,layers=list(range(27)),graph_outputs_validated=True,
                samples_ms={s:[2. if s[0]=='A' else 1.8]*20 for s in ORDER}))
    result=summarize(raw);assert result['decision']=='LOCAL_OPERATOR_PASS'
    assert result['full_candidate_tokens']=='NOT_RUN' and json.loads(json.dumps(result))==result
    bad=copy.deepcopy(raw);bad['sweeps'][0]['samples_ms']['B1']=[1.7]*20;bad['sweeps'][0]['samples_ms']['B2']=[2.01]*20
    assert summarize(bad)['decision']=='NO_GAIN','Good mean hid a failed mirror'
    for change in ('repeat','missing','graph','time'):
        bad=copy.deepcopy(raw)
        if change=='repeat':bad['numerical'][0]['candidate_repeat_exact']=False
        if change=='missing':bad['numerical'].pop()
        if change=='graph':bad['sweeps'][0]['graph_outputs_validated']=False
        if change=='time':bad['sweeps'][0]['samples_ms']['A1'][0]=float('nan')
        try:summarize(bad)
        except ValueError:pass
        else:raise AssertionError('Bad evidence accepted: '+change)
    print('FC_OUT_SPLITK4_CPU_CHECK_PASS; coverage, launch contract and synthetic statistics only; GPU NOT_RUN')


if __name__=='__main__':main()
