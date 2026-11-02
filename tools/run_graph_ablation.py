#!/usr/bin/env python3
"""Frozen one-factor gates, B1/B8 screen, independent ABBA, optional four loads."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from mlp_native_common import ROOT,git,sha,write
from graph_ablation_common import BASE,CONFIG,VARIANTS,ORDER,identity


def preflight(before):
    from run_mlp_block_dispatch import validate_checkout
    if before['branch']!='feat/graph-ablation-revival':raise ValueError('Expected experiment branch')
    validate_checkout(dict(branch='feat/mlp-block-dispatch',worktree=before['status']))
    git('merge-base','--is-ancestor',BASE,'HEAD')
    allowed=('graph_ablation/','tools/graph_ablation','tools/run_graph_ablation.py','tools/review_graph_ablation.py','tools/check_graph_ablation.py','docs/analysis/graph-ablation-revival/')
    changed=git('diff','--name-only',BASE,'HEAD').splitlines()
    if any(not n.startswith(allowed) for n in changed):raise ValueError('Protected/source paths changed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['screen','abba','four'],default='screen')
    p.add_argument('--variant',choices=VARIANTS,action='append')
    p.add_argument('--abba-evidence',type=Path,help='Required for four: exact successful ABBA directory')
    args=p.parse_args();variants=[v for v in VARIANTS if (v in args.variant if args.variant else not v.startswith('revive_'))]
    if 'revive_double_add' in variants and len(variants)!=1:p.error('Double Add must run as a standalone candidate/session')
    if args.phase!='screen' and len(variants)!=1:p.error('ABBA/four requires exactly one --variant')
    if args.phase=='four' and args.abba_evidence is None:p.error('four requires --abba-evidence')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    before=identity();write(out/'identity.json',before)
    write(out/'config.json',dict(policy=CONFIG,phase=args.phase,variants=variants))
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    processes=[];states={v:dict(status='NOT_RUN') for v in variants}
    write(out/'status.json',states)
    env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(CONFIG['seed']))
    def launch(name,variant,mode):
        if identity()!=before:raise ValueError('Source identity changed before worker')
        command=[sys.executable,'-u',str(ROOT/'tools/graph_ablation_worker.py'),
                 '--out',str(out/name),'--mode',mode,'--phase',args.phase]
        item=dict(name=name,variant=variant,argv=command,started_utc=datetime.now(timezone.utc).isoformat())
        processes.append(item);write(out/'processes.json',processes)
        with (out/(name+'.processes.txt')).open('x') as f:subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'],stdout=f,check=True)
        print('START',name,'log='+str(out/(name+'.log')),flush=True)
        with (out/(name+'.log')).open('x') as f:
            r=subprocess.run(command,cwd=ROOT,env=dict(env,PROGEN_GRAPH_VARIANT=variant),stdout=f,stderr=subprocess.STDOUT)
        item.update(exit_code=r.returncode,finished_utc=datetime.now(timezone.utc).isoformat());write(out/'processes.json',processes)
        if identity()!=before:raise ValueError('Source identity changed after worker')
        print('FINISH',name,'exit='+str(r.returncode),flush=True)
        if r.returncode:
            failure=out/name/'failure.json'
            error=json.loads(failure.read_text())['error'] if failure.exists() else 'Missing worker evidence'
            decision='NUMERICAL_FAILURE' if 'NUMERICAL_FAILURE' in error else 'GRAPH_CAPTURE_FAILURE' if 'capture' in error.lower() else 'INCONCLUSIVE'
            raise RuntimeError(decision+': '+name+': '+error)
    fatal=None;review_failed=False
    try:
        preflight(before)
        if args.phase=='four':
            from review_graph_ablation import review,read
            import shutil
            prior=args.abba_evidence.resolve()
            report=review(prior)
            rows=report['variants'][variants[0]]['loads']
            wanted='REVIVAL_PERFORMANCE_CANDIDATE' if variants[0].startswith('revive_') else 'REMOVE_BETTER'
            if report['phase']!='abba' or not all(r['decision']==wanted for r in rows.values()):
                raise ValueError('ABBA has not passed both screening loads')
            if read(prior/'identity.json')!=before:raise ValueError('ABBA source identity differs')
            shutil.copytree(prior,out/'prior-abba')
        launch('tokens-control','control','tokens')
        if args.phase=='four':
            from review_graph_ablation import environment_key
            if environment_key(out/'tokens-control')!=environment_key(out/'prior-abba/tokens-control'):
                raise ValueError('ABBA environment/assets changed')
        # Complete every selected candidate's gates before the first performance worker.
        from review_graph_ablation import gate,environment_key
        cases=json.loads((out/'cases.json').read_text())['loads']
        for variant in variants:
            try:
                launch('tokens-'+variant,variant,'tokens')
                gate(out/('tokens-'+variant),cases)
                if environment_key(out/('tokens-'+variant))!=environment_key(out/'tokens-control'):
                    raise ValueError('Environment/assets differ: no comparable performance test')
                states[variant]=dict(status='GATED')
            except Exception as exc:
                states[variant]=dict(status='STOPPED',decision=str(exc).split(':')[0],error=str(exc))
                print('STOP_CANDIDATE',variant,str(exc),flush=True)
            write(out/'status.json',states)
        for variant in variants:
            if states[variant]['status']!='GATED':continue
            try:
                for stage in (['A1','B1'] if args.phase=='screen' else ORDER):
                    launch(variant+'-'+stage,'control' if stage[0]=='A' else variant,'bench')
                states[variant]=dict(status='COMPLETED')
            except Exception as exc:
                states[variant]=dict(status='STOPPED',decision=str(exc).split(':')[0],error=str(exc))
                print('STOP_CANDIDATE',variant,str(exc),flush=True)
            write(out/'status.json',states)
    except Exception as exc:
        fatal=str(exc);traceback.print_exc()
    finally:
        write(out/'identity-after.json',identity())
        try:
            if fatal:raise ValueError(fatal)
            from review_graph_ablation import review
            report=review(out,verify=False)
        except Exception as exc:
            review_failed=True
            report=dict(decision='INCONCLUSIVE',error=str(exc))
        write(out/'report.json',report)
        write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p!=out/'evidence-sha256.json'})
        print('EXACT_RUN='+str(out),flush=True)
        print(json.dumps(report,ensure_ascii=False),flush=True)
    return 1 if fatal or review_failed or any(s['status']!='COMPLETED' for s in states.values()) else 0

if __name__=='__main__':sys.exit(main())
