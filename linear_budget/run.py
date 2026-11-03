"""One fixed diagnostic session; package evidence even on failure."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from run_storage import create_run_dir,set_run_permissions
from linear_budget.policy import BASE,POLICY,summarize
from linear_budget.probe import write


def read(p):return json.loads(p.read_text())
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def telemetry(folder,label):
    path=shutil.which('rocm-smi')
    if not path:
        write(folder/(label+'-device.json'),dict(available=False,reason='rocm-smi not found'))
        return
    try:
        r=subprocess.run([path,'--json'],capture_output=True,text=True,timeout=20)
        write(folder/(label+'-device.json'),dict(command=[path,'--json'],exit_code=r.returncode,
                                              stdout=r.stdout,stderr=r.stderr))
    except subprocess.TimeoutExpired:
        write(folder/(label+'-device.json'),dict(available=False,reason='read-only device snapshot timeout'))


def review(folder):
    if read(folder/'policy.json')!=POLICY:raise ValueError('Policy differs')
    files=list((folder/'benchmark/raw').glob('*/result.json'))
    if len(files)!=1:raise ValueError('Expected one original benchmark record')
    baseline=read(folder/'benchmark/runtime.json');probe=read(folder/'probe/runtime.json')
    if baseline!=probe:raise ValueError('Runtime or actual source differs between fresh processes')
    prerequisite=read(folder/'prerequisite.json')['runtime_identity']
    if {k:baseline[k] for k in prerequisite}!=prerequisite:
        raise ValueError('Model/native/environment differs from accepted runtime; inspect before reuse')
    cases=read(folder/'cases.json')['loads'][1:3]
    layouts=read(folder/'probe/input-layouts.json')
    expected={(c['id'],p,r,l) for c in cases for p in POLICY['positions'][c['id']] for r in POLICY['roles'] for l in range(27)}
    actual=[(r['load'],r['position'],r['role'],r['layer']) for r in layouts]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Missing/duplicate sampled layouts')
    for name in ('sampled-outputs.json','graph-outputs.json'):
        rows=read(folder/'probe'/name)
        if len(rows)!=2 or any(r['load']!=c['id'] or r['outputs']!=c['reference_outputs'] for r,c in zip(rows,cases)):
            raise ValueError('NUMERICAL_FAILURE: saved real outputs differ')
    return summarize(read(folder/'probe/raw.json'),read(files[0]))


def run(folder):
    head=git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'):raise ValueError('Tracked changes')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT,check=True)
    if any(not p.startswith('linear_budget/') for p in git('diff','--name-only',BASE,head).splitlines()):
        raise ValueError('Inference/control path changed')
    prerequisite=read(ROOT/'load23/confirmation_prerequisite.json')
    frozen=prerequisite['source_sha256']
    if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h for p,h in frozen.items()):
        raise ValueError('Frozen computation differs')
    sources=set(frozen)|{p for p in git('ls-files').splitlines() if p.endswith('.py') and p.startswith(('linear_budget/','load23_scoped/'))}
    write(folder/'identity.json',dict(head=head,base=BASE,sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(sources)}))
    write(folder/'policy.json',POLICY);write(folder/'prerequisite.json',prerequisite)
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261101')
    for stage in ('benchmark','probe'):
        if git('rev-parse','HEAD')!=head or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Source changed during diagnostic')
        telemetry(folder,stage+'-before')
        print('START',stage,flush=True)
        with (folder/(stage+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',str(ROOT/'linear_budget'/(stage+'.py')),'--out',str(folder/stage)],
                             cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/(stage+'-exit.json'),dict(exit_code=r.returncode))
        telemetry(folder,stage+'-after')
        print('FINISH',stage,r.returncode,flush=True)
        if r.returncode:raise ValueError('Worker failed; inspect '+stage+'.log')
    report=review(folder);write(folder/'report.json',report)
    print('DECISION',report['status'],'not a Merge decision',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--review',type=Path)
    args=parser.parse_args()
    if args.review:
        if (args.review/'exit-code.txt').read_text().strip()!='0':raise SystemExit('Run failed; inspect logs')
        if review(args.review)!=read(args.review/'report.json'):raise SystemExit('Report differs from raw evidence')
        print('LINEAR_BUDGET_OFFLINE_CHECK_PASS')
    else:
        folder=create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
        archive=folder.parent/(folder.name+'.tar');code=0
        try:run(folder)
        except Exception as exc:
            code=1;write(folder/'failure.json',dict(status='STOPPED',error=str(exc),traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            (folder/'exit-code.txt').write_text(str(code)+'\n');set_run_permissions(folder)
            with tarfile.open(archive,'w',dereference=False) as t:t.add(folder,arcname=folder.name)
            archive.chmod(0o777);print('EVIDENCE_TAR',archive,flush=True)
        sys.exit(code)
