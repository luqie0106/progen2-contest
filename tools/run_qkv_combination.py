#!/usr/bin/env python3
"""Fail-closed HIP smoke -> four-load ABBA; preserve all process evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
from qkv_combination_status import ALLOWED_UNTRACKED, validate_workspace_status

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in git('ls-files').splitlines() if (ROOT/name).is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=ROOT/'data/qkv-combination')
    args = parser.parse_args()
    os.chdir(ROOT)
    args.output_root.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='abba-',dir=args.output_root.resolve()))
    print(f'EXACT_RUN={run}',flush=True)
    env = dict(os.environ,PROGEN_ATTENTION_BACKEND='sdpa-math',PROGEN_QKV_LAYOUT='native',
               PROGEN_MLP_VARIANT='custom-gelu',PROGEN_MLP_DTYPE='float32',PROGEN_QKV_GROUPED='1')
    manifest = dict(started_utc=now(), git_commit=git('rev-parse','HEAD'),
                    git_branch=git('branch','--show-current'),git_status=git('status','--porcelain'),
                    source_sha256=hashes(),allowed_untracked_paths=sorted(ALLOWED_UNTRACKED),
                    argv=sys.argv,python=sys.executable,
                    platform=platform.platform(),hostname=platform.node(),
                    environment={k:v for k,v in env.items() if k.startswith(('PROGEN_','HIP_','ROCR_','CUDA_','OMP_','MKL_','HSA_','PYTORCH_'))},
                    processes=[],status='running')
    def save():
        (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def execute(name,cmd):
        row=dict(name=name,argv=cmd,command=shlex.join(cmd),started_utc=now())
        manifest['processes'].append(row)
        save()
        with (run/(name+'.stdout')).open('wb') as out, (run/(name+'.stderr')).open('wb') as err:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=out,stderr=err)
        row.update(exit_code=result.returncode,finished_utc=now())
        save()
        if result.returncode:
            raise RuntimeError(f'{name} exited {result.returncode}; see {run}')
    save()
    try:
        assert manifest['git_branch']=='exp/qkv-fp32-optimized', 'Wrong branch'
        validate_workspace_status(manifest['git_status'])
        execute('environment',[sys.executable,'-m','pip','freeze'])
        execute('processes-before',['ps','-eo','pid,ppid,stat,etime,args'])
        execute('static',[sys.executable,'tools/check_qkv_fp32_optimized.py'])
        execute('identity-check',[sys.executable,'tools/check_qkv_combination_identity.py'])
        for name,entry in [('smoke-A','attention_rope_layout'),('smoke-B','qkv_fp32_optimized')]:
            execute(name,[sys.executable,'tools/qkv_combination_worker.py','--mode','smoke',
                          '--entry',entry,'--out',str(run/name)])
        execute('smoke-review',[sys.executable,'tools/review_qkv_combination.py',str(run),'--smoke-only'])
        for stage in ('A1','B1','B2','A2'):
            execute('processes-'+stage,['ps','-eo','pid,ppid,stat,etime,args'])
            entry='qkv_fp32_optimized' if stage.startswith('B') else 'attention_rope_layout'
            execute(stage,[sys.executable,'tools/qkv_combination_worker.py','--mode','bench',
                           '--entry',entry,'--out',str(run/stage)])
        assert hashes()==manifest['source_sha256'], 'Source changed during run'
        assert git('rev-parse','HEAD')==manifest['git_commit'] and git('status','--porcelain')==manifest['git_status']
        execute('processes-after',['ps','-eo','pid,ppid,stat,etime,args'])
        manifest['status']='completed'
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest.update(finished_utc=now(),git_commit_after=git('rev-parse','HEAD'),
                        git_status_after=git('status','--porcelain'),source_sha256_after=hashes())
        save()
        (run/'exit-code.txt').write_text('0\n' if manifest['status']=='completed' else '1\n')
    # Review runs after the finalized acquisition manifest, outside all timed intervals.
    try:
        execute('review',[sys.executable,'tools/review_qkv_combination.py',str(run)])
    except BaseException as exc:
        manifest.update(status='review_failed',error=f'{type(exc).__name__}: {exc}')
        save()
        (run/'exit-code.txt').write_text('1\n')
        raise
    print(f'COMPLETE_RUN={run}',flush=True)


if __name__ == '__main__':
    main()
