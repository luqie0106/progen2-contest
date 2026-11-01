#!/usr/bin/env python3
"""One finite native screen; advance gates automatically only on saved evidence."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import traceback
from mlp_native_common import BASE, ROOT, git, sha, sources, write
from mlp_native_environment import launch_environment
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=ROOT/'data/mlp-native')
    p.add_argument('--stage',choices=('screen','model','all'),default='all')
    p.add_argument('--session',type=Path,help='Exact existing screen session, required only for --stage model')
    args=p.parse_args()
    if args.stage=='model' and args.session is None:p.error('--stage model requires --session')
    if args.stage!='model' and args.session is not None:p.error('--session only for --stage model')
    if git('branch','--show-current')!='exp/mlp-fp32-gemm-native':
        raise ValueError('Run only on independent exp/mlp-fp32-gemm-native branch')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=ROOT,check=True)
    if git('diff','--name-only') or git('diff','--cached','--name-only'):
        raise ValueError('Commit experiment changes first; no dirty tracked source')
    # Protect the runtime and benchmark; experiment files are additions only.
    protected=['baseline','public_test.py','tools/benchmark_inference.py','progen2',
               'attention_core','attention_rope_layout','qkv_fp32_optimized','qkv_grouped',
               'mlp_fusion','rope_cache','rope_fp32_fused','rope_fp32_fused_mlp','rope_sdpa']
    if git('diff',BASE,'--',*protected):raise ValueError('Protected integration files differ from base')
    args.output_root.mkdir(parents=True,exist_ok=True)
    out=args.session.resolve() if args.session else Path(tempfile.mkdtemp(prefix='session-',dir=args.output_root.resolve()))
    print('SESSION='+str(out),flush=True)
    identity=dict(base_commit=BASE,branch=git('branch','--show-current'),commit=git('rev-parse','HEAD'),
                  git_status=git('status','--short'),sources=sources())
    manifest=dict(identity=identity,started_utc=datetime.now(timezone.utc).isoformat(),status='running',processes=[])
    if args.stage=='model':
        from mlp_native_common import verify_gate
        verify_gate(out)
        if any((out/name).exists() for name in ('numerical-A','numerical-B','A1','B1','B2','A2')):
            raise ValueError('Model phases already exist; preserve original session and start a fresh experiment')
        old=json.loads((out/'manifest.json').read_text())
        if old['identity']!=identity:raise ValueError('Identity changed since screen; no mixed evidence')
        manifest=old
        write(out/'manifest-screen.json',old)
    write(out/'manifest.json',manifest)
    def run(name,argv):
        child_env=launch_environment(os.environ)
        controls=('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING')
        row=dict(name=name,argv=[sys.executable]+argv,
                 inherited_tunable_env={k:os.environ.get(k) for k in controls},
                 child_tunable_env={k:child_env[k] for k in controls})
        manifest['processes'].append(row)
        write(out/'manifest.json',manifest)
        print('BEGIN '+name,flush=True)
        with open(out/(name+'.stdout'),'w') as stdout,open(out/(name+'.stderr'),'w') as stderr:
            result=subprocess.run(row['argv'],cwd=ROOT,stdout=stdout,stderr=stderr,env=child_env)
        row['exit_code']=result.returncode;write(out/'manifest.json',manifest)
        print('END '+name+' exit='+str(result.returncode),flush=True)
        if result.returncode:raise RuntimeError('Stage failed: '+name+'; inspect its stdout/stderr')
    try:
        os.environ['MLP_NATIVE_SESSION']=str(out)
        if args.stage!='model':
            run('screen',[str(ROOT/'tools/mlp_native_worker.py'),'--out',str(out)])
        gate=json.loads((out/'gate2.json').read_text()) if (out/'gate2.json').exists() else {'passed':False}
        if gate['passed'] and args.stage!='screen':
            for phase,entry in [('numerical-A','qkv_fp32_optimized'),('numerical-B','mlp_native'),
                                 ('A1','qkv_fp32_optimized'),('B1','mlp_native'),
                                 ('B2','mlp_native'),('A2','qkv_fp32_optimized')]:
                target=out/phase
                if target.exists():raise ValueError('Refuse overwriting existing phase '+phase)
                run(phase,[str(ROOT/'tools/mlp_native_model.py'),'--session',str(out),'--out',str(target),
                     '--entry',entry,'--mode','numerical' if phase.startswith('numerical') else 'bench'])
        manifest['status']='completed'
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        manifest['identity_after']=dict(commit=git('rev-parse','HEAD'),git_status=git('status','--short'),sources=sources())
        manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
        write(out/'manifest.json',manifest)
        subprocess.run([sys.executable,str(ROOT/'tools/review_mlp_native.py'),str(out)],cwd=ROOT,check=False)
        archive=Path(str(out)+'.'+args.stage+'.tar.gz')
        with tarfile.open(archive,'x:gz') as tar:tar.add(out,arcname=out.name)
        print('ARTIFACT='+str(archive),flush=True)


if __name__=='__main__':main()
