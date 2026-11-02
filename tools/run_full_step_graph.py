#!/usr/bin/env python3
"""Full-token/lifecycle gates then one frozen A/B/C/C/B/A four-load session."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

from mlp_native_common import ROOT,git,sha,write,sources
from full_step_graph_common import BASE,CONFIG,ENTRIES,ORDER
from mlp_integration_abccba import read


def identity():
    return dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                status=git('status','--porcelain'),sources=sources())


def preflight(before):
    from run_mlp_block_dispatch import validate_checkout
    if before['branch']!='feat/full-step-decode-graph':raise ValueError('Expected feat/full-step-decode-graph')
    validate_checkout(dict(branch='feat/mlp-block-dispatch',worktree=before['status']))
    git('merge-base','--is-ancestor',BASE,'HEAD')
    original=set(git('ls-tree','-r','--name-only',BASE).splitlines())
    changed=git('diff','--name-only',BASE,'--').splitlines()
    if any(n in original and not n.startswith(('docs/','reports/')) for n in changed):
        raise ValueError('Existing source changed from frozen current combination')
    return dict(base=git('rev-parse',BASE),new_paths=changed,existing_sources_unchanged=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    before=identity();write(out/'identity.json',before);write(out/'config.json',CONFIG)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    processes=[];write(out/'processes.json',processes)
    try:
        write(out/'preflight.json',preflight(before))
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(CONFIG['seed']))
        for stage in ['tokens-'+s for s in ENTRIES]+ORDER:
            if identity()!=before:raise ValueError('Checkout changed before '+stage)
            side=stage[-1] if stage.startswith('tokens-') else stage[0]
            command=[sys.executable,'-u',str(ROOT/'tools/full_step_graph_worker.py'),
                     '--side',side,'--mode','tokens' if stage.startswith('tokens-') else 'bench',
                     '--out',str(out/stage)]
            item=dict(stage=stage,argv=command,started_utc=datetime.now(timezone.utc).isoformat())
            processes.append(item);write(out/'processes.json',processes)
            with (out/(stage+'.processes.txt')).open('x') as snapshot:
                subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'],stdout=snapshot,check=True)
            print('START',stage,'log='+str(out/(stage+'.log')),flush=True)
            with (out/(stage+'.log')).open('x') as log:
                completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            item.update(exit_code=completed.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
            write(out/'processes.json',processes)
            print('FINISH',stage,'exit='+str(completed.returncode),flush=True)
            if completed.returncode:
                failure=read(out/stage,'failure.json') if (out/stage/'failure.json').exists() else {}
                raise ValueError('Worker failed, no retry: '+stage+' '+failure.get('error',''))
            if identity()!=before:raise ValueError('Checkout changed after '+stage)
            if stage=='tokens-C':
                # Offline revalidation of all outputs/progression before any timing.
                from review_full_step_graph import token_gate
                write(out/'token-gate.json',token_gate(out))
        write(out/'identity-after.json',identity())
        from review_full_step_graph import review
        report=review(out,False)
    except Exception as exc:
        report=dict(decision='NUMERICAL_FAILURE' if 'NUMERICAL_FAILURE' in str(exc) else 'INCONCLUSIVE',
                    error=str(exc),traceback=traceback.format_exc(),merge='NOT_DONE')
        traceback.print_exc()
    write(out/'identity-after.json',identity());write(out/'report.json',report)
    write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print('EXACT_RUN='+str(out),flush=True);print(report['decision'],flush=True)
    return 0 if report['decision'] in ('PERFORMANCE_CANDIDATE','INCONCLUSIVE_OR_NO_GAIN') else 1


if __name__=='__main__':sys.exit(main())
