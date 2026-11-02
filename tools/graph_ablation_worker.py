#!/usr/bin/env python3
"""One fresh process. Observations execute outside the unchanged benchmark timers."""
import argparse
import inspect
import json
from pathlib import Path
import runpy
import sys
import traceback
from mlp_native_common import ROOT,sha,write
from graph_ablation_common import CONFIG,identity
from graph_ablation_evidence import save_case
from full_step_graph_common import lifecycle,check_progress
sys.path.insert(0,str(ROOT))


def compare(case,outputs):
    same=sum(a==b for x,y in zip(outputs,case['reference_outputs']) for a,b in zip(x,y))
    total=case['batch_size']*case['new_tokens']
    return dict(same=same,total=total)


def audit(solution):
    """Inspect the actual bindings, not inherited construction metadata."""
    import torch
    from mlp_native.runtime import load_native
    native=load_native();plans=[]
    for b in solution.blocks:
        cells=dict(zip(b._mlp_decode.__code__.co_freevars,(c.cell_contents for c in b._mlp_decode.__closure__)))
        row={}
        for role in ('fc_in','fc_out'):
            value=cells[role]
            row[role]=type(value.__self__).__name__ if inspect.ismethod(value) or hasattr(value,'__self__') else type(value).__name__
        row['activation']=type(cells['act']).__name__;plans.append(row)
    v=solution.variant
    expected='Linear' if v=='no_native_mlp' else 'LinearPlan'
    if any(p[r]!=expected for p in plans for r in ('fc_in','fc_out')):raise ValueError('Actual MLP route differs')
    if any(p['activation']!=('NewGELUActivation' if v=='no_custom_gelu' else 'FusedNewGELU') for p in plans):
        raise ValueError('Actual activation differs')
    rope=solution._rope.__module__+'.'+solution._rope.__name__
    expected_rope={'no_expanded':'graph_ablation.kernel.compact','no_joint':'graph_ablation.kernel.separate'}.get(v,'full_step_graph.kernel.apply_joint_position')
    if rope!=expected_rope:raise ValueError('Actual RoPE differs')
    if solution.decode_mode!='graph' or any(p.dtype!=torch.float32 for p in solution.model.parameters()):
        raise ValueError('Graph/FP32 contract differs')
    names=set(solution._step.__code__.co_names)
    if ('_original_qkv' in names)!=(v=='no_grouped_qkv') or ('_double_add' in names)!=(v=='revive_double_add'):
        raise ValueError('Actual step route differs')
    if len(solution._original_qkv)!=27:raise ValueError('Expected matched spare QKV weights')
    model_source=Path(inspect.getsourcefile(type(solution.model.transformer)))
    if sha(model_source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'):raise ValueError('Actual model source differs')
    return dict(variant=v,max_positions=solution.max_len,plans=plans,rope=rope,step_code_sha256=__import__('hashlib').sha256(solution._step.__code__.co_code).hexdigest(),
                native=dict(path=native.library(),sha256=sha(native.library()),version=native.version()),
                metadata=solution.metadata,step_names=sorted(names),spare_qkv_bytes=sum(m.weight.numel()*m.weight.element_size() for m in solution._original_qkv),model_source_sha256=sha(model_source),
                assets={str(p.relative_to(solution.model_dir)):sha(p) for p in solution.model_dir.glob('*') if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                tokenizer_sha256=sha(solution.tokenizer_path))


def operator_gate(solution,out):
    import torch
    from full_step_graph.kernel import apply_joint_position
    records=[]
    # Device-position adapter including last legal context position, with graph replay.
    for batch in (1,4,8):
        packed=torch.randn((batch,1,3*solution.width),device=solution.device)
        if solution.variant=='no_grouped_qkv':q,_,k=solution._split_original(packed)
        else:
            q,_,k=packed.split(solution.width,dim=-1)
            shape=(batch,1,solution.heads,solution.head_width)
            q,k=q.view(shape),k.view(shape)
        position=torch.zeros((),dtype=torch.long,device=solution.device)
        attention=solution.blocks[0].attn
        sin,cos=solution.rope_tables.fixed_pos_embedding(q[...,:attention.rotary_dim],seq_len=solution.max_len)
        for _ in range(3):solution._rope(q,k,solution.sin,solution.cos,position)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):captured=solution._rope(q,k,solution.sin,solution.cos,position)
        for pos in (0,31,287,575,solution.max_len-1):
            position.fill_(pos)
            expected=apply_joint_position(q,k,sin,cos,position)
            eager=solution._rope(q,k,solution.sin,solution.cos,position)
            g.replay();torch.cuda.synchronize()
            for mode,actual in (('eager',eager),('graph',captured)):
                passed=all(torch.equal(a.view(torch.int32),b.view(torch.int32)) for a,b in zip(actual,expected))
                case=dict(kind='rope',batch=batch,position=pos,mode=mode)
                proof=save_case(out,'rope-B%d-P%d-%s'%(batch,pos,mode),case,
                    dict(query=q,key=k,reference_sin=sin[pos],reference_cos=cos[pos],
                         decode_sin=solution.sin[pos],decode_cos=solution.cos[pos]),expected,actual)
                records.append(dict(batch=batch,position=pos,mode=mode,graph_bitwise=passed,**proof,
                                    query_stride=list(q.stride()),key_stride=list(k.stride()),
                                    query_offset=q.storage_offset(),key_offset=k.storage_offset()))
                write(out/'operator-gate.json',records)
                if not passed:
                    torch.save(dict(query=q.cpu(),key=k.cpu(),expected=[t.cpu() for t in expected],actual=[t.cpu() for t in actual]),out/'operator-failure.pt')
                    raise ValueError('NUMERICAL_FAILURE: RoPE adapter bits')
    if solution.variant=='revive_double_add':
        from graph_ablation.residual import launch
        for batch in (1,4,8):
            a,m,x=[torch.randn((batch,1,1536),device=solution.device) for _ in range(3)]
            # Reproducible edge bits exercise NaN propagation, signed zero and magnitudes.
            bits=torch.tensor([0, -2147483648, 2139095040, -8388608, 2143289345, -4194303,
                               2139095041,1,8388607,2139095039],dtype=torch.int32,device=solution.device).view(torch.float32)
            for i,t in enumerate((a,m,x)):t.flatten()[:bits.numel()].copy_(bits.roll(i))
            expected=(a+m)+x
            for _ in range(3):launch(a,m,x,'nan-right')
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):actual,compiled=launch(a,m,x,'nan-right')
            g.replay();torch.cuda.synchronize()
            from graph_ablation.artifacts import artifacts
            folder=out/('double-add-B%d'%batch);folder.mkdir()
            proof=artifacts(compiled,folder,'nan-right')
            bits_proof=save_case(out,'double-add-B%d'%batch,dict(kind='double-add',batch=batch),
                                 dict(a=a,m=m,x=x),[expected],[actual])
            if not proof['passed']:raise ValueError('NUMERICAL_FAILURE: ordered-add compiler contract')
            if not torch.equal(actual.view(torch.int32),expected.view(torch.int32)):
                torch.save(dict(a=a.cpu(),m=m.cpu(),x=x.cpu(),expected=expected.cpu(),actual=actual.cpu()),out/'operator-failure.pt')
                raise ValueError('NUMERICAL_FAILURE: ordered add bits')
            records.append(dict(double_add_batch=batch,graph_bitwise=True,**bits_proof))
    write(out/'operator-gate.json',records)


def real_add_gate(solution,out,load):
    """One extra untimed eager step on real request state; no observers in the captured graph."""
    import torch
    launch=solution._double_add
    path=out/'real-add-gate.json'
    records=json.loads(path.read_text()) if path.exists() else []
    def observed(a,m,x,variant):
        y,compiled=launch(a,m,x,variant)
        expected=(a+m)+x
        passed=torch.equal(y.view(torch.int32),expected.view(torch.int32))
        layer=len(records)%27
        proof=save_case(out,'real-add-%s-L%d'%(load,layer),dict(kind='real-add',load=load,layer=layer),
                        dict(a=a,m=m,x=x),[expected],[y])
        records.append(dict(load=load,layer=layer,bitwise=passed,**proof))
        write(path,records)
        if not passed:
            torch.save(dict(a=a.cpu(),m=m.cpu(),x=x.cpu(),expected=expected.cpu(),actual=y.cpu()),out/'real-add-failure.pt')
            raise ValueError('NUMERICAL_FAILURE: real ordered-add boundary')
        return y,compiled
    original_logits,original_decode_logits=solution._last_logits,solution._decode_logits
    solution._double_add=observed
    try:
        with torch.inference_mode(),solution._math():solution._step()
    finally:
        solution._double_add=launch
        solution._last_logits,solution._decode_logits=original_logits,original_decode_logits


def run(args):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    import random
    random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed'])
    before=environment(torch);write(args.out/'environment-before.json',before);require_runtime(torch,before)
    if not str(before['arch']).startswith('gfx936'):raise ValueError('Frozen native plans require gfx936')
    cases=json.loads((args.out.parent/'cases.json').read_text())['loads']
    original_load,original_validate=contest.load_solution,contest.validate_outputs
    holder={};records=[]
    def load(*a,**kw):
        solution=original_load(*a,**kw);holder['solution']=solution
        write(args.out/'runtime.json',audit(solution));return solution
    def observe(outputs,case):
        d=holder['solution'].diagnostics()
        check_progress(d,'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])
        if not torch.isfinite(holder['solution']._last_logits).all():raise ValueError('NUMERICAL_FAILURE: nonfinite logits')
        return d
    selected=cases if args.phase=='four' else cases[:2]
    def validate(value,batch,tokens):
        value=original_validate(value,batch,tokens)
        i=len(records);case=selected[i//9];slot=i%9
        row=dict(load=case['id'],phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured',outputs=value)
        if slot:
            row['diagnostics']=observe(value,case)
            previous=[r for r in records if r['load']==case['id'] and 'diagnostics' in r]
            if previous and row['diagnostics']['capture_count']!=previous[-1]['diagnostics']['capture_count']:
                raise ValueError('GRAPH_CAPTURE_FAILURE: recapture after warmup')
        if slot>=4:
            row['comparison']=compare(case,value)
        records.append(row);write(args.out/'outputs.json',records)
        if slot>=4 and row['comparison']['same']!=row['comparison']['total']:
            raise ValueError('NUMERICAL_FAILURE: benchmark tokens')
        return value
    try:
        if args.mode=='tokens':
            s=load(ROOT/'graph_ablation',ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
            with torch.inference_mode():operator_gate(s,args.out)
            for case in cases:
                s.reset();outputs=original_validate(s.generate(case['prefixes'],case['new_tokens']),case['batch_size'],case['new_tokens'])
                row=dict(load=case['id'],outputs=outputs,comparison=compare(case,outputs),diagnostics=observe(outputs,case))
                records.append(row);write(args.out/'outputs.json',records)
                if row['comparison']['same']!=row['comparison']['total']:raise ValueError('NUMERICAL_FAILURE: full tokens')
                if s.variant=='revive_double_add':real_add_gate(s,args.out,case['id'])
            extra=[]
            for request in lifecycle(cases):
                outputs=original_validate(s.generate(request['prefixes'],request['tokens']),request['batch'],request['tokens'])
                d=s.diagnostics();check_progress(d,'C',request['batch'],request['length'],request['tokens'])
                extra.append(dict(request=request,outputs=outputs,diagnostics=d));write(args.out/'lifecycle.json',extra)
            if extra[0]['outputs']!=extra[2]['outputs'] or extra[0]['outputs']!=extra[4]['outputs']:
                raise ValueError('NUMERICAL_FAILURE: lifecycle state leak')
            if s.variant!='control':
                control=json.loads((args.out.parent/'tokens-control/lifecycle.json').read_text())
                if [r['outputs'] for r in extra]!=[r['outputs'] for r in control]:raise ValueError('NUMERICAL_FAILURE: lifecycle control mismatch')
            from review_graph_ablation import gate
            gate(args.out,cases)
        else:
            contest.load_solution,contest.validate_outputs=load,validate
            sys.argv=['benchmark_inference.py','--submission','graph_ablation','--device','cuda:0',
                      '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(args.out/'raw')]
            if args.phase!='four':
                for case in selected:sys.argv.extend(['--load',case['id']])
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
            if len(records)!=9*len(selected):raise ValueError('Incomplete benchmark')
    finally:
        contest.load_solution,contest.validate_outputs=original_load,original_validate
        write(args.out/'environment-after.json',environment(torch))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['tokens','bench'],required=True);p.add_argument('--phase',choices=['screen','abba','four'],default='screen')
    args=p.parse_args();args.out.mkdir(exist_ok=False)
    write(args.out/'identity.json',identity())
    try:run(args)
    except Exception as exc:
        write(args.out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc()));traceback.print_exc();sys.exit(1)
