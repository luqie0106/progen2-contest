#!/usr/bin/env python3
"""Two explicitly launched premerge sessions, same-round integration/v4/Graph controls."""
import argparse
from datetime import datetime,timezone
import inspect
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import traceback

from mlp_native_common import ROOT,git,sha,write,sources
from mlp_integration_abccba import read
from mlp_dispatch_abba_common import verify_manifest
from mlp_dispatch_tokens_common import validate_cases,compare_tokens
from full_step_graph_common import ORDER,lifecycle,summarize,check_progress

INTEGRATION='6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56'
CANDIDATE='d5c8dcc'
V4='e60971a'
V4_SHA='b9671cf65030d6833f477ebad0862fb6a5a27b82dc1503c7605af5831e884117'
ENTRIES=dict(A='qk_joint_rope',B='external_v4',C='full_step_graph')
CONFIG=dict(integration=INTEGRATION,candidate=CANDIDATE,v4=V4,entries=ENTRIES,order=ORDER,
            seed=20261101,warmup=3,repeat=5,rounds=['round01','round02'],
            rule='Every load: both mirrored C/A and C/B means faster, max(C)<min(A) and max(C)<min(B)',
            automatic_retry=False,profiler=False,automatic_merge=False,merge_accept=False)


def identity():
    return dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                status=git('status','--porcelain'),sources=sources())


def preflight(before):
    from run_mlp_block_dispatch import validate_checkout
    if before['branch']!='exp/full-step-graph-premerge':raise ValueError('Expected exp/full-step-graph-premerge')
    validate_checkout(dict(branch='feat/mlp-block-dispatch',worktree=before['status']))
    for commit in (INTEGRATION,CANDIDATE,V4):git('merge-base','--is-ancestor',commit,'HEAD')
    original=set(git('ls-tree','-r','--name-only',INTEGRATION).splitlines())
    changed=git('diff','--name-only',INTEGRATION,'--').splitlines()
    if any(n in original and not n.startswith(('docs/','reports/')) for n in changed):
        raise ValueError('Existing integration control source changed')
    for commit,paths in ((CANDIDATE,['full_step_graph','full_step_eager','mlp_native','mlp_block_dispatch']),
                         (V4,['external_v4'])):
        if git('diff','--name-only',commit,'--',*paths):raise ValueError('Frozen candidate/control changed')
    if sha(ROOT/'external_v4/solution.py')!=V4_SHA:raise ValueError('External v4 differs')
    return dict(integration=INTEGRATION,candidate=git('rev-parse',CANDIDATE),v4=git('rev-parse',V4),
                real_merge_ancestry=True,frozen_control_and_candidate=True)


def progress(solution,side):
    if side=='A':return None
    if side=='C':
        result=solution.diagnostics()
        result['graph_object_id']=id(solution._graph)
        return result
    import torch
    torch.cuda.synchronize(solution.device)
    return dict(mode='external-v4',graph_present=solution._graph is not None,
                graph_object_id=id(solution._graph),capacity=solution._cache_key[1],
                counter=int(solution._counter.item()) if solution._counter is not None else None,
                position=int(solution._pos_buf.item()) if solution._pos_buf is not None else None,
                visible=int((solution._mask_buf==0).sum().item()) if solution._mask_buf is not None else None,
                all_kv_fp32=all(t.dtype==torch.float32 for t in (*solution._k_cache,*solution._v_cache)),
                kv_pointers=[t.data_ptr() for t in (*solution._k_cache,*solution._v_cache)])


def validate_progress(diag,side,b,l,g):
    if side in ('A','C'):
        check_progress(diag,side,b,l,g);return
    if (not diag['graph_present'] or diag['counter']!=g or diag['position']!=l+g-1
            or diag['visible']!=l+g-1 or diag['capacity']!=l+g or not diag['all_kv_fp32']
            or len(diag['kv_pointers'])!=54 or len(set(diag['kv_pointers']))!=54):
        raise ValueError('External v4 Graph/state verification failed; no eager fallback acceptance')


def exact(case,value):
    row=compare_tokens(case,value,case['reference_outputs'])
    if row['same']!=row['total']:raise ValueError('NUMERICAL_FAILURE: full sequence mismatch')
    return row['total']


def worker(out,side,mode):
    sys.path.insert(0,str(ROOT))
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    from mlp_dispatch_token_worker import seed
    seed(torch);before=environment(torch);write(out/'environment-before.json',before);require_runtime(torch,before)
    if not str(before['arch']).startswith('gfx936'):raise ValueError('Frozen plans require gfx936')
    cases=read(out.parent,'cases.json')['loads'];validate_cases(cases)
    original_load,original_validate=contest.load_solution,contest.validate_outputs
    holder={};records=[]

    def load(*args,**kwargs):
        solution=original_load(*args,**kwargs);holder['solution']=solution
        blocks=list(solution.model.transformer.h)
        if len(blocks)!=27 or solution.model.training or any(p.dtype!=torch.float32 for p in solution.model.parameters()):
            raise ValueError('Expected 27 eval FP32 blocks')
        if any(hasattr(b,'_mlp_decode')!=(side=='C') for b in blocks):raise ValueError('Wrong MLP installation')
        actual=Path(inspect.getsourcefile(type(solution)))
        if sha(actual)!=sha(ROOT/ENTRIES[side]/'solution.py'):raise ValueError('Wrong loaded entry source')
        model_source=Path(inspect.getsourcefile(type(solution.model.transformer)))
        if sha(model_source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'):raise ValueError('Wrong model source')
        runtime=dict(entry=ENTRIES[side],metadata=solution.metadata,entry_sha256=sha(actual),
            model_source_sha256=sha(model_source),model_config=solution.model.config.to_dict(),
            tokenizer_sha256=sha(solution.tokenizer_path),
            assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                    if p.is_file() and p.suffix in ('.json','.bin','.safetensors')})
        if side in ('A','C'):
            from qk_joint_rope_worker import identity as installed_identity
            from types import SimpleNamespace
            from full_step_graph_worker import installed_metadata
            meta=solution.metadata if side=='A' else installed_metadata(solution,'C')
            proxy=SimpleNamespace(model=solution.model,rope_tables=solution.rope_tables,device=solution.device,metadata=meta)
            runtime['installed_model']=installed_identity(proxy,'qk_joint_rope')
        if side=='C':
            from mlp_native.runtime import load_native
            native=load_native();runtime['native']=dict(path=native.library(),sha256=sha(native.library()),version=native.version())
            for block in blocks:
                cells=dict(zip(block._mlp_decode.__code__.co_freevars,(c.cell_contents for c in block._mlp_decode.__closure__)))
                for role in ('fc_in','fc_out'):
                    if cells[role].__name__!='forward' or type(cells[role].__self__).__name__!='LinearPlan':
                        raise ValueError('Wrong native MLP binding')
        write(out/'runtime.json',runtime)
        return solution

    def validate(value,b,g):
        value=original_validate(value,b,g)
        if mode=='bench':
            i=len(records);case=cases[i//9];slot=i%9
            phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
            row=dict(load=case['id'],phase=phase,outputs=value)
            if phase!='reference':
                row['diagnostics']=progress(holder['solution'],side)
                validate_progress(row['diagnostics'],side,b,case['prefix_tokens'],g)
            records.append(row);write(out/'outputs.json',records)
            if phase=='measured':exact(case,value)
        return value

    contest.load_solution,contest.validate_outputs=load,validate
    try:
        if mode=='tokens':
            solution=load(ROOT/ENTRIES[side],ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
            if side=='C':
                from full_step_graph_kernel_check import check
                write(out/'kernel-check.json',check(solution,out));seed(torch)
            for case in cases:
                solution.reset()
                value=original_validate(solution.generate(case['prefixes'],case['new_tokens']),case['batch_size'],case['new_tokens'])
                diag=progress(solution,side);validate_progress(diag,side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
                records.append(dict(load=case['id'],outputs=value,diagnostics=diag));write(out/'outputs.json',records)
                exact(case,value)
            extra=[]
            for i,request in enumerate(lifecycle(cases)):
                # No caller reset: each entry must guarantee independent requests itself.
                value=original_validate(solution.generate(request['prefixes'],request['tokens']),request['batch'],request['tokens'])
                diag=progress(solution,side);validate_progress(diag,side,request['batch'],request['length'],request['tokens'])
                extra.append(dict(request=request,outputs=value,diagnostics=diag));write(out/'lifecycle.json',extra)
                if side!='A' and value!=read(out.parent/'tokens-A','lifecycle.json')[i]['outputs']:
                    raise ValueError('NUMERICAL_FAILURE: lifecycle differs from integration')
        else:
            sys.argv=['benchmark_inference.py','--submission',ENTRIES[side],'--device','cuda:0',
                      '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(out/'raw')]
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
            if len(records)!=36:raise ValueError('Incomplete benchmark observation')
    finally:
        contest.load_solution,contest.validate_outputs=original_load,original_validate
        write(out/'environment-after.json',environment(torch))


def token_gate(root):
    cases=read(root,'cases.json')['loads'];validate_cases(cases);positions=0;extras={}
    for side in ENTRIES:
        folder=root/('tokens-'+side);rows=read(folder,'outputs.json')
        if len(rows)!=4:raise ValueError('Incomplete token gate')
        for case,row in zip(cases,rows):
            if row['load']!=case['id']:raise ValueError('Wrong token workload')
            positions+=exact(case,row['outputs'])
            validate_progress(row['diagnostics'],side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
        extras[side]=read(folder,'lifecycle.json')
        if len(extras[side])!=5:raise ValueError('Incomplete lifecycle')
        for request,row in zip(lifecycle(cases),extras[side]):
            if row['request']!=request:raise ValueError('Lifecycle inputs differ')
            validate_progress(row['diagnostics'],side,request['batch'],request['length'],request['tokens'])
        extra=extras[side]
        if not(extra[0]['outputs']==extra[2]['outputs']==extra[4]['outputs']):raise ValueError('NUMERICAL_FAILURE: A/B/A leak')
        if side!='A' and not(extra[0]['diagnostics']['kv_pointers']==extra[1]['diagnostics']['kv_pointers']==extra[2]['diagnostics']['kv_pointers']):
            raise ValueError('Same-shape KV reallocation')
    if any([r['outputs'] for r in extras[s]]!=[r['outputs'] for r in extras['A']] for s in ('B','C')):
        raise ValueError('NUMERICAL_FAILURE: lifecycle differs from integration')
    kernel=read(root/'tokens-C','kernel-check.json')
    expected={(b,p,m) for b in (1,4,8) for p in (0,31,287,575,1023) for m in ('eager','graph')}
    if (kernel['status']!='PASS' or len(kernel['cases'])!=30 or
        {(r['batch'],r['position'],r['mode']) for r in kernel['cases']}!=expected or
        not all(r['bitwise'] for r in kernel['cases'])):raise ValueError('Failed/missing kernel gate')
    return dict(status='COMBINATION_TOKEN_LIFECYCLE_PASS',public_positions=positions)


def review(root,hashes=True):
    if hashes:verify_manifest(root)
    if read(root,'config.json')!=CONFIG:raise ValueError('Protocol differs')
    before=read(root,'identity.json')
    if before!=read(root,'identity-after.json'):raise ValueError('Checkout changed')
    if sha(root/'cases.json')!=before['sources']['public_test_data/public_cases.json']:
        raise ValueError('Saved cases differ from frozen source identity')
    expected=['tokens-'+s for s in ENTRIES]+ORDER;processes=read(root,'processes.json')
    if [p['stage'] for p in processes]!=expected or any(p.get('exit_code')!=0 for p in processes):raise ValueError('Incomplete/reordered processes')
    gate=token_gate(root);cases=read(root,'cases.json')['loads'];times={str(c['id']):{} for c in cases}
    common_env=None;common_assets=None;native=None;positions=0
    for stage in expected:
        folder=root/stage;side=stage[-1] if stage.startswith('tokens-') else stage[0]
        env=read(folder,'environment-after.json');runtime=read(folder,'runtime.json')
        if common_env is None:common_env=env
        if common_env!=env:raise ValueError('Runtime environment differs')
        asset={k:runtime[k] for k in ('assets','tokenizer_sha256','model_source_sha256','model_config')}
        if common_assets is None:common_assets=asset
        if common_assets!=asset:raise ValueError('Model/tokenizer differs')
        if runtime['entry']!=ENTRIES[side]:raise ValueError('Entry differs')
        if runtime['entry_sha256']!=before['sources'][ENTRIES[side]+'/solution.py']:
            raise ValueError('Loaded entry differs from frozen source identity')
        if side=='B' and runtime['entry_sha256']!=V4_SHA:raise ValueError('External v4 changed')
        if side=='C':
            if native is None:native=runtime['native']
            if native!=runtime['native']:raise ValueError('Native library differs')
        if stage.startswith('tokens-'):continue
        records=read(folder,'outputs.json')
        if len(records)!=36:raise ValueError('Incomplete benchmark outputs')
        for i,case in zip(range(0,36,9),cases):
            rows=records[i:i+9]
            if [r['phase'] for r in rows]!=['reference']+['warmup']*3+['measured']*5:raise ValueError('Wrong phases')
            for row in rows:
                if row['load']!=case['id']:raise ValueError('Wrong output workload')
                if row['phase']!='reference':validate_progress(row['diagnostics'],side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
                if row['phase']=='measured':
                    positions+=exact(case,row['outputs'])
                    if side!='A':
                        for key in ('graph_object_id','kv_pointers'):
                            if row['diagnostics'][key]!=rows[3]['diagnostics'][key]:raise ValueError('Measured preparation/reallocation')
                        if side=='C' and row['diagnostics']['capture_count']!=rows[3]['diagnostics']['capture_count']:
                            raise ValueError('Measured recapture')
        files=list((folder/'raw').glob('*/result.json'))
        if len(files)!=1:raise ValueError('Wrong raw benchmark count')
        raw=json.loads(files[0].read_text())
        if raw['status']!='completed' or raw['warmup_per_load']!=3 or raw['repeat_per_load']!=5:raise ValueError('Wrong benchmark policy')
        if [r['load_id'] for r in raw['loads']]!=list(times):raise ValueError('Wrong raw workloads')
        for case,row in zip(cases,raw['loads']):
            if len(row['runs'])!=5 or any(r['same']!=r['total'] or r['total']!=case['batch_size']*case['new_tokens'] for r in row['runs']):
                raise ValueError('NUMERICAL_FAILURE: raw consistency')
            times[row['load_id']][stage]=[r['time_s'] for r in row['runs']]
    result=summarize(times)
    result.update(round=read(root,'launcher.json')['round'],entries=ENTRIES,token_gate=gate,
                  measured_public_positions=positions,status='ROUND_EVIDENCE_REVIEW_REQUIRED',merge_accept=False)
    return result


def compare(first,second):
    a,b=review(first),review(second)
    launch_a,launch_b=read(first,'launcher.json'),read(second,'launcher.json')
    if [a['round'],b['round']]!=CONFIG['rounds']:raise ValueError('Need declared round01 then round02')
    if first.resolve()==second.resolve():raise ValueError('Same session cannot count twice')
    if launch_a['host']!=launch_b['host'] or launch_a['os_session_id']==launch_b['os_session_id']:
        raise ValueError('Require same host and separately launched OS/SSH sessions')
    if launch_b['started_utc']<=read(first,'finished.json')['utc']:raise ValueError('Rounds overlap or are reordered')
    ia,ib=read(first,'identity.json'),read(second,'identity.json')
    if ia['head']!=ib['head'] or ia['sources']!=ib['sources']:raise ValueError('Code changed across sessions')
    for stage in ['tokens-'+s for s in ENTRIES]+ORDER:
        if read(first/stage,'environment-after.json')!=read(second/stage,'environment-after.json'):
            raise ValueError('Environment changed across sessions')
        ra,rb=read(first/stage,'runtime.json'),read(second/stage,'runtime.json')
        for key in ('assets','tokenizer_sha256','model_source_sha256','model_config','native'):
            if ra.get(key)!=rb.get(key):raise ValueError('Runtime/assets changed across sessions: '+key)
    passed=all(r['decision']=='PERFORMANCE_CANDIDATE' for r in (a,b))
    return dict(status='PREMERGE_EVIDENCE_READY_FOR_REVIEW' if passed else 'PREMERGE_NOT_PASSED',
                round01=a,round02=b,merge_accept=False,integration_merge='NOT_DONE',main='UNCHANGED',
                note='Both sessions preserved separately; no pooled acceptance or automatic final sign-off')


def repeat_preflight(first,launcher,before):
    prior=review(first)
    if prior['round']!='round01' or prior['decision']!='PERFORMANCE_CANDIDATE':
        raise ValueError('round01 did not pass; preserve/review it before a new experiment')
    previous=read(first,'launcher.json');original=read(first,'identity.json')
    if launcher['host']!=previous['host'] or launcher['os_session_id']==previous['os_session_id']:
        raise ValueError('round02 requires same host and a separate SSH/OS session')
    if launcher['started_utc']<=read(first,'finished.json')['utc']:raise ValueError('round01 not finished before round02')
    if before['head']!=original['head'] or before['sources']!=original['sources']:
        raise ValueError('Code changed after round01')


def run(root,round_name,first=None):
    root.mkdir(parents=True,exist_ok=False)
    before=identity();write(root/'identity.json',before);write(root/'config.json',CONFIG)
    write(root/'launcher.json',dict(round=round_name,host=platform.node(),pid=os.getpid(),parent_pid=os.getppid(),
                                  os_session_id=os.getsid(0),started_utc=datetime.now(timezone.utc).isoformat()))
    (root/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    processes=[];write(root/'processes.json',processes)
    try:
        write(root/'preflight.json',preflight(before))
        if round_name=='round02':repeat_preflight(first,read(root,'launcher.json'),before)
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(CONFIG['seed']))
        for stage in ['tokens-'+s for s in ENTRIES]+ORDER:
            if identity()!=before:raise ValueError('Checkout changed')
            side=stage[-1] if stage.startswith('tokens-') else stage[0]
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--side',side,
                     '--mode','tokens' if stage.startswith('tokens-') else 'bench','--out',str(root/stage)]
            item=dict(stage=stage,argv=command);processes.append(item);write(root/'processes.json',processes)
            print('START',stage,'log='+str(root/(stage+'.log')),flush=True)
            with (root/(stage+'.log')).open('x') as log:
                completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            item['exit_code']=completed.returncode;write(root/'processes.json',processes)
            print('FINISH',stage,'exit='+str(completed.returncode),flush=True)
            if completed.returncode:
                failure=read(root/stage,'failure.json') if (root/stage/'failure.json').exists() else {}
                raise ValueError('Worker stopped, no retry: '+stage+' '+failure.get('error',''))
            if identity()!=before:raise ValueError('Checkout changed')
            if stage=='tokens-C':write(root/'token-gate.json',token_gate(root))
        write(root/'identity-after.json',identity());result=review(root,False)
    except Exception as exc:
        result=dict(status='INCONCLUSIVE',error=str(exc),traceback=traceback.format_exc(),merge_accept=False)
        traceback.print_exc()
    write(root/'identity-after.json',identity());write(root/'report.json',result)
    write(root/'finished.json',dict(utc=datetime.now(timezone.utc).isoformat()))
    write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})
    print('EXACT_RUN='+str(root),flush=True);print(json.dumps(result,indent=2),flush=True)
    return 0 if 'decision' in result else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','worker','review','compare'))
    parser.add_argument('--out',type=Path);parser.add_argument('--round',choices=CONFIG['rounds'])
    parser.add_argument('--side',choices=ENTRIES);parser.add_argument('--mode',choices=('tokens','bench'))
    parser.add_argument('--first',type=Path);parser.add_argument('--second',type=Path)
    args=parser.parse_args()
    if args.action=='compare':
        if args.first is None or args.second is None:parser.error('compare requires --first and --second')
        print(json.dumps(compare(args.first.resolve(),args.second.resolve()),indent=2));sys.exit(0)
    if args.out is None:parser.error('--out required')
    out=args.out.resolve()
    if args.action=='review':print(json.dumps(review(out),indent=2));sys.exit(0)
    if args.action=='run':
        if args.round is None:parser.error('run requires --round')
        if args.round=='round02' and args.first is None:parser.error('round02 requires --first with the exact completed round01 directory')
        sys.exit(run(out,args.round,args.first.resolve() if args.first else None))
    if args.side is None or args.mode is None:parser.error('worker requires --side and --mode')
    out.mkdir(exist_ok=False)
    try:worker(out,args.side,args.mode)
    except Exception as exc:
        write(out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
        traceback.print_exc();sys.exit(1)
