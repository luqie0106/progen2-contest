#!/usr/bin/env python3
"""Full public Tokens/lifecycle or original Benchmark; diagnostics outside timers."""
import argparse
import importlib.util
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from decode_attention_common import ENTRIES, PIN_SHA, Stop, bind_run_cache, metrics, write
from full_step_graph_common import check_progress, lifecycle
from mlp_native_common import sha


def pin_native(path,out):
    path=Path(path).resolve(strict=True)
    if sha(path)!=PIN_SHA:raise Stop('NOT_TESTED','Verified integration MLP binary differs')
    spec=importlib.util.spec_from_file_location(path.stem,path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    from mlp_native import runtime
    runtime.load_native=lambda:native
    sys.modules[path.stem]=native
    write(out/'extension-pin.json',dict(path=str(path),sha256=PIN_SHA))


def run(args):
    out=args.out
    bind_run_cache(out)
    from cross_module_gemm_worker import runtime,record_model
    torch,contest,_=runtime(out)
    pin_native(args.native_so,out)
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    records=[];captures=[]
    def prepare(solution):
        record_model(out,solution)
        if args.side=='B':
            write(out/'attention-runtime.json',dict(path=solution._attention_native.__file__,
                   sha256=sha(solution._attention_native.__file__)))
        capture=solution._capture
        def checked_capture():
            before=getattr(solution,'_attention_calls',0)
            try:capture()
            except Exception as exc:raise Stop('GRAPH_INCOMPATIBLE','model capture: '+str(exc)) from exc
            calls=getattr(solution,'_attention_calls',0)-before
            if args.side=='B' and calls!=108:
                raise Stop('GRAPH_INCOMPATIBLE','Expected 27 attention calls x (3 warmups+1 capture)')
            captures.append(dict(key=list(solution._key),attention_calls=calls,capture_count=solution._capture_count))
            write(out/'captures.json',captures)
        solution._capture=checked_capture
        return solution
    def inspect(solution):
        diag=solution.diagnostics()
        request=solution._request
        check_progress(diag,'C',request['batch'],request['prefix'],request['generated'])
        if not bool(torch.isfinite(solution._last_logits).all()):
            raise Stop('NUMERICAL_FAILURE','Nonfinite full-model logits')
        if args.side=='B' and solution._attention_calls!=108*solution._capture_count:
            raise Stop('GRAPH_INCOMPATIBLE','Python attention executed outside capture warmups')
        return dict(diag,graph_object=id(solution._graph))
    if args.mode=='tokens':
        solution=prepare(contest.load_solution(ROOT/ENTRIES[args.side],ROOT/'progen2/checkpoints/progen2-medium',
                                               ROOT/'progen2/tokenizer.json','cuda:0'))
        # Actual joined-layout inputs, all 27 layers, one Decode step for every public load.
        if args.side=='B':
            solution.decode_mode='eager';direct=solution._attend;local=[]
            def observed(layer,q):
                from torch.nn import functional as F
                expected=F.scaled_dot_product_attention(q,solution._keys[layer],solution._values[layer],
                     attn_mask=solution._visible.view(1,1,1,-1),dropout_p=0.0,is_causal=False,scale=solution.scales[layer])
                actual=direct(layer,q);result=metrics(torch,actual,expected)
                result.update(layer=layer,batch=q.shape[0],capacity=solution._key[1])
                local.append(result);write(out/'actual-input.json',local)
                if not result['passed']:
                    torch.save(dict(q=q.cpu(),k=solution._keys[layer].cpu(),v=solution._values[layer].cpu(),
                                    mask=solution._visible.cpu(),reference=expected.cpu(),output=actual.cpu()),out/'actual-input-failure.pt')
                    raise Stop('NUMERICAL_FAILURE','Actual-input attention: '+str(result))
                return actual
            solution._attend=observed
            try:
                for case in cases:
                    if solution.generate(case['prefixes'],2)!=[r[:2] for r in case['reference_outputs']]:
                        raise Stop('NUMERICAL_FAILURE','Actual-input two-token mismatch')
                if len(local)!=108:raise ValueError('Incomplete actual-input gate')
            finally:
                solution._attend=direct;solution.decode_mode='graph'
                solution._attention_calls=0;solution._key=None
        # Prefill-only request must never call candidate attention.
        calls=getattr(solution,'_attention_calls',0)
        first=solution.generate(cases[0]['prefixes'],1)
        if first!=[r[:1] for r in cases[0]['reference_outputs']]:
            raise Stop('NUMERICAL_FAILURE','Prefill-only Token mismatch')
        if getattr(solution,'_attention_calls',0)!=calls:
            raise Stop('GRAPH_INCOMPATIBLE','Prefill entered Decode-only attention')
        for case in cases:
            print('FULL_TOKEN',args.side,case['id'],flush=True)
            value=contest.validate_outputs(solution.generate(case['prefixes'],case['new_tokens']),
                                            case['batch_size'],case['new_tokens'])
            diag=inspect(solution)
            row=dict(load=case['id'],outputs=value,diagnostics=diag,exact_match=value==case['reference_outputs'])
            records.append(row);write(out/'tokens.json',records)
            if not row['exact_match']:raise Stop('NUMERICAL_FAILURE','Full Token mismatch '+case['id'])
        requests=lifecycle(cases)
        # Reuse the established five 8-token requests; no redundant full-generation reruns.
        extra=[]
        control=json.loads((args.control/'lifecycle.json').read_text()) if args.side=='B' else None
        for index,request in enumerate(requests):
            value=solution.generate(request['prefixes'],request['tokens']) # Deliberately no caller reset.
            diag=inspect(solution)
            extra.append(dict(request=request,outputs=value,diagnostics=diag));write(out/'lifecycle.json',extra)
            if control is not None and value!=control[index]['outputs']:
                raise Stop('NUMERICAL_FAILURE','Lifecycle mismatch '+str(index))
        if not (extra[0]['outputs']==extra[2]['outputs']==extra[4]['outputs']):
            raise Stop('NUMERICAL_FAILURE','8-token request state leak')
        a,b=extra[0]['diagnostics'],extra[2]['diagnostics']
        if any(a[k]!=b[k] for k in ('capture_count','graph_object','kv_pointers')):
            raise Stop('GRAPH_INCOMPATIBLE','Same-shape A/B/A recaptured/reallocated')
        write(out/'status.json',dict(passed=True,mode='tokens',loads=4,lifecycle=len(extra),prefill_unchanged=True))
    else:
        original_load=contest.load_solution;original_validate=contest.validate_outputs
        holder={};slots={};stable={}
        warmup,repeat=(1,2) if args.mode=='screen' else (3,5)
        def load(*a,**kw):
            solution=prepare(original_load(*a,**kw));holder['solution']=solution
            return solution
        def validate(value,batch,count):
            value=original_validate(value,batch,count)
            key=(batch,count);slot=slots.get(key,0);slots[key]=slot+1
            if slot==0:return value # Stored reference validation, not a request.
            solution=holder['solution'];diag=inspect(solution)
            current=tuple(diag['kv_pointers']),diag['capture_count'],diag['graph_object']
            if slot<=warmup:stable[key]=current
            elif current!=stable[key]:raise Stop('GRAPH_INCOMPATIBLE','Measured recapture/storage change')
            case=next(c for c in cases if (c['batch_size'],c['new_tokens'])==key)
            records.append(dict(load=case['id'],phase='warmup' if slot<=warmup else 'measured',
                                outputs=value,diagnostics=diag));write(out/'requests.json',records)
            if slot>warmup and value!=case['reference_outputs']:
                raise Stop('NUMERICAL_FAILURE','Measured full Token mismatch')
            return value
        contest.load_solution,contest.validate_outputs=load,validate
        try:
            sys.argv=['benchmark_inference.py','--submission',str(ROOT/ENTRIES[args.side]),'--device','cuda:0',
                      '--warmup',str(warmup),'--repeat',str(repeat),'--output-root',str(out/'benchmark')]
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
        finally:contest.load_solution,contest.validate_outputs=original_load,original_validate
        write(out/'status.json',dict(passed=True,mode=args.mode,side=args.side,warmup=warmup,repeat=repeat))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--side',choices=('A','B'),required=True)
    p.add_argument('--mode',choices=('tokens','screen','formal'),required=True)
    p.add_argument('--native-so',type=Path,required=True);p.add_argument('--control',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    try:run(args)
    except BaseException as exc:
        import traceback
        write(args.out/'status.json',dict(passed=False,decision=getattr(exc,'decision','NOT_TESTED'),
                                        error=str(exc),traceback=traceback.format_exc()))
        raise
