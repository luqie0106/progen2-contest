#!/usr/bin/env python3
"""HIP only: independent numeric -> full-model numeric -> launch -> micro -> ABBA."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from qkv_combination_status import validate_workspace_status

ROOT=Path(__file__).resolve().parents[1]
BASE='8a0d526b5f7ce49a30736d05c841aee093e30c01'
ENV=dict(PROGEN_ATTENTION_BACKEND='sdpa-math',PROGEN_QKV_LAYOUT='native',
         PROGEN_MLP_VARIANT='custom-gelu',PROGEN_MLP_DTYPE='float32',
         PROGEN_QKV_GROUPED='1',PROGEN_QK_JOINT_ROPE='1')


def now():return datetime.now(timezone.utc).isoformat()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb')as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def hashes():return {p:digest(ROOT/p)for p in git('ls-files').splitlines()if (ROOT/p).is_file()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=ROOT/'data/qk-joint-rope')
    args=p.parse_args();os.chdir(ROOT)
    assert git('branch','--show-current')=='feat/qk-joint-rope','Wrong branch'
    validate_workspace_status(git('status','--porcelain'))
    subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=ROOT,check=True)
    import torch
    assert torch.version.hip and torch.cuda.is_available(),'Real HIP required; nothing was run'
    args.output_root.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix='session-',dir=args.output_root.resolve()))
    print(f'EXACT_RUN={run}',flush=True)
    env=dict(os.environ,**ENV)
    manifest=dict(status='running',decision='INCONCLUSIVE',started_utc=now(),base=BASE,
        git_commit=git('rev-parse','HEAD'),git_status=git('status','--porcelain'),
        git_branch=git('branch','--show-current'),source_sha256=hashes(),
        torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(0),
        environment={k:v for k,v in env.items()if k.startswith(('PROGEN_','HIP_','CUDA_','HSA_','ROCR_','OMP_','MKL_','PYTORCH_'))},
        model_sha256=digest(ROOT/'progen2/checkpoints/progen2-medium/pytorch_model.bin'),
        tokenizer_sha256=digest(ROOT/'progen2/tokenizer.json'),processes=[])
    def save(): (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def stable():
        assert git('rev-parse','HEAD')==manifest['git_commit']
        assert git('status','--porcelain')==manifest['git_status']
        assert hashes()==manifest['source_sha256'],'Source changed during experiment'
    def execute(name,command):
        stable();row=dict(name=name,argv=command,command=shlex.join(command),started_utc=now())
        manifest['processes'].append(row);save();print(f'STAGE={name}',flush=True)
        with (run/(name+'.stdout')).open('wb')as out,(run/(name+'.stderr')).open('wb')as err:
            r=subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=err)
        row.update(exit_code=r.returncode,finished_utc=now());save()
        if r.returncode:raise RuntimeError(f'{name} failed; inspect {run}')
        stable()
    def worker(name,mode,entry,load=None):
        command=[sys.executable,'tools/qk_joint_rope_worker.py','--mode',mode,'--entry',entry,'--out',str(run/name)]
        if load:command+=['--load',load]
        execute(name,command)
    try:
        save()
        execute('environment',[sys.executable,'-m','pip','freeze'])
        execute('processes-before',['ps','-eo','pid,ppid,stat,etime,args'])
        execute('kernel-numeric',[sys.executable,'tools/check_qk_joint_rope.py','--device','cuda:0','--output',str(run/'kernel-numeric')])
        assert json.loads((run/'kernel-numeric/result.json').read_text())['status']=='passed'
        worker('numeric-A','numeric','qkv_fp32_optimized')
        worker('numeric-B','numeric','qk_joint_rope')
        assert all(json.loads((run/n/'result.json').read_text())['status']=='passed'for n in ['numeric-A','numeric-B'])
        for side,entry in [('A','qkv_fp32_optimized'),('B','qk_joint_rope')]:
            for label,load in [('B1','load1_b1_l32_g256'),('B8','load2_b8_l32_g256')]:
                worker(f'profile-{side}-{label}','profile',entry,load)
        execute('launch-review',[sys.executable,'tools/review_qk_joint_rope.py',str(run),'--launch-only'])
        execute('micro',[sys.executable,'tools/bench_qk_joint_rope.py','--output',str(run/'micro')])
        for stage in ('A1','B1','B2','A2'):
            execute('processes-'+stage,['ps','-eo','pid,ppid,stat,etime,args'])
            worker(stage,'bench','qk_joint_rope'if stage.startswith('B')else 'qkv_fp32_optimized')
        execute('review',[sys.executable,'tools/review_qk_joint_rope.py',str(run)])
        manifest.update(status='completed',decision=json.loads((run/'review.json').read_text())['benchmark']['decision'])
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc))
        gates=list(run.glob('kernel-numeric/result.json'))+list(run.glob('numeric-*/result.json'))
        if any(json.loads(g.read_text()).get('status')=='NUMERICAL_FAILURE'for g in gates):
            manifest['decision']='NUMERICAL_FAILURE'
        for result in run.glob('[AB][12]/raw/*/result.json'):
            data=json.loads(result.read_text())
            if any(s['same']!=s['total']for l in data.get('loads',[])for s in l.get('runs',[])):
                manifest['decision']='NUMERICAL_FAILURE'
        raise
    finally:
        manifest.update(finished_utc=now(),git_commit_after=git('rev-parse','HEAD'),
                        git_status_after=git('status','--porcelain'),source_sha256_after=hashes())
        save();(run/'exit-code.txt').write_text('0\n'if manifest['status']=='completed'else '1\n')
    print(f'COMPLETE_RUN={run}\nDECISION={manifest["decision"]}',flush=True)


if __name__=='__main__':main()
