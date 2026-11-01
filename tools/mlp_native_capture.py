"""Untimed real-model two-step captures, all-layer metadata, three saved layers."""
import inspect
import json
from pathlib import Path
from mlp_native_common import ROOT, MS, ROLES, compare, sha, tensor_info, write


def capture(out, torch, contest):
    solution=contest.load_solution(ROOT/'qkv_fp32_optimized',ROOT/'progen2/checkpoints/progen2-medium',
                                   ROOT/'progen2/tokenizer.json','cuda:0')
    from qkv_combination_worker import identity
    runtime=identity(solution,'qkv_fp32_optimized')
    source=Path(inspect.getsourcefile(type(solution.model.transformer)))
    if sha(source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'):
        raise ValueError('Loaded model implementation differs from reviewed repository')
    runtime.update(model_source=str(source),model_source_sha256=sha(source),
                   model_config=solution.model.config.to_dict(),
                   model_assets={str(p):sha(p) for p in sorted(solution.model_dir.glob('*'))
                                 if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                   tokenizer_sha256=sha(solution.tokenizer_path))
    write(out/'model-runtime.json',runtime)
    mlps=[(p,m) for p,m in solution.model.named_modules() if type(m).__name__=='ProGenMLP']
    if len(mlps)!=27: raise ValueError('Expected 27 real MLPs')
    records=[]; saved={}; weights={}; hooks=[]; context={}
    def cpu_copy(t):
        # Preserve stride and original logical values; original storage offset is
        # recorded separately. No assumption of contiguous capture serialization.
        result=torch.empty_strided(t.shape,t.stride(),dtype=t.dtype,device='cpu')
        result.copy_(t.detach()); return result
    def hook(layer,path,role):
        def record(module,args,output):
            x=args[0]; w=module.weight; b=module.bias
            if b is None or x.dtype!=torch.float32 or w.dtype!=torch.float32:
                raise ValueError('Actual Linear is not FP32 with bias')
            expected=(6144,1536) if role=='fc_in' else (1536,6144)
            if tuple(w.shape)!=expected: raise ValueError('Actual model dimensions differ')
            m=x.numel()//x.shape[-1]
            if m not in MS: raise ValueError('Unexpected real M')
            row=dict(load=context['load'],layer=layer,path=path+'.'+role,role=role,M=m,
                     phase='decode' if x.shape[-2]==1 else 'prefill',input=tensor_info(x),
                     weight=tensor_info(w),bias=tensor_info(b),output=tensor_info(output),
                     math='Y = X_flat @ W.T + bias',column_major=dict(transA='T',transB='N',
                     m=w.shape[0],n=m,k=w.shape[1],lda=w.shape[1],ldb=x.shape[-1],
                     ldc=w.shape[0],alpha=1,beta=1,bias_initializes_C=True))
            records.append(row)
            if layer in (0,13,26):
                key=f'{context["load"]}:{layer}:{role}:{row["phase"]}'
                saved[key]=dict(input=cpu_copy(x),meta=row)
                wk=f'{layer}:{role}'
                if wk not in weights: weights[wk]=dict(weight=cpu_copy(w),bias=cpu_copy(b))
        return record
    for layer,(path,m) in enumerate(mlps):
        for role in ROLES: hooks.append(getattr(m,role).register_forward_hook(hook(layer,path,role)))
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    outputs=[]
    try:
        for case in cases:
            context['load']=case['id']; solution.reset()
            value=solution.generate(case['prefixes'],2)
            reference=[s[:2] for s in case['reference_outputs']]
            outputs.append(dict(load=case['id'],outputs=value,reference=reference,equal=value==reference))
            write(out/'capture-outputs.json',outputs)
            if value!=reference: raise ValueError('NUMERICAL_FAILURE: default short capture')
    finally:
        for h in hooks:h.remove()
    write(out/'semantics.json',records)
    if {r['M'] for r in records}!=set(MS): raise ValueError('Capture misses real problem sizes')
    # Refuse native-incompatible layouts rather than quietly making model inputs contiguous.
    if any(not r[k]['contiguous'] for r in records for k in ('input','weight','bias')):
        raise RuntimeError('Native route requires explicit design for observed noncontiguous layout')
    torch.save(dict(calls=saved,weights=weights),out/'real-calls.pt')
    write(out/'capture.json',dict(status='completed',tensor_file='real-calls.pt',
          sha256=sha(out/'real-calls.pt'),saved_layers=[0,13,26],calls=len(records),
          saved_calls=len(saved),M=sorted(MS),short_capture_not_full_benchmark=True))
    return solution,saved,weights
