"""Launch once, retain raw evidence and package even on numeric/compiler failure."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from run_storage import create_run_dir,set_run_permissions
from linear_budget.probe import write
from linear_budget.run import git,read,telemetry
from fc_out_splitk4.policy import BASE,POLICY,summarize


def review(folder):
    if read(folder/'policy.json')!=POLICY:raise ValueError('Saved policy differs')
    actual=read(folder/'probe/runtime.json');expected=read(folder/'prerequisite.json')['runtime_identity']
    if {k:actual[k] for k in expected}!=expected:raise ValueError('Runtime/model/native differs from accepted identity')
    cases=read(folder/'cases.json')['loads'][1:3];outputs=read(folder/'probe/reference-outputs.json')
    if len(outputs)!=2 or any(r['load']!=c['id'] or r['outputs']!=c['reference_outputs'] for r,c in zip(outputs,cases)):
        raise ValueError('Reference full Tokens differ')
    raw=read(folder/'probe/raw.json')
    import torch
    shapes={c['id']:(c['batch_size'],1,1536) for c in cases}
    for row in raw['numerical']:
        expected_file='values/'+row['load']+f"-p{row['position']}-l{row['layer']}.pt"
        if row['evidence_file']!=expected_file:raise ValueError('Numeric output identity/path differs')
        path=(folder/'probe'/row['evidence_file']).resolve()
        if not path.is_relative_to((folder/'probe').resolve()):raise ValueError('Numeric artifact outside evidence directory')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['evidence_sha256']:raise ValueError('Numeric artifact hash differs')
        values=torch.load(path,map_location='cpu',weights_only=True)
        refs,candidates=values['native'],values['candidate']
        if len(refs)!=3 or len(candidates)!=3:raise ValueError('Missing repeated operator outputs')
        if row['load'] not in shapes or any(t.dtype!=torch.float32 or tuple(t.shape)!=shapes[row['load']] for t in (*refs,*candidates)):
            raise ValueError('Numeric tensor shape/precision differs')
        finite=all(bool(torch.isfinite(t).all()) for t in (*refs,*candidates))
        close=finite and all(torch.allclose(t,refs[0],atol=POLICY['atol'],rtol=POLICY['rtol']) for t in candidates)
        repeat=all(torch.equal(candidates[0],t) for t in candidates[1:])
        native_repeat=all(torch.equal(refs[0],t) for t in refs[1:])
        if (finite,bool(close),repeat,native_repeat)!=(row['finite'],row['allclose'],row['candidate_repeat_exact'],row['native_repeat_exact']):
            raise ValueError('Saved numeric decision differs from repeated tensors')
    for kernels in raw['kernels'].values():
        for record in kernels.values():
            for kind in ('hsaco','amdgcn'):
                if kind in record:
                    item=record[kind]
                    path=(folder/'probe'/item['file']).resolve()
                    if not path.is_relative_to((folder/'probe').resolve()):raise ValueError('Kernel artifact outside evidence directory')
                    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                        raise ValueError('Saved candidate kernel artifact differs')
    return summarize(raw)


def run(folder):
    head=git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'):raise ValueError('Tracked changes')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT,check=True)
    if any(not p.startswith('fc_out_splitk4/') for p in git('diff','--name-only',BASE,head).splitlines()):
        raise ValueError('Existing inference or diagnostic code changed')
    prerequisite=read(ROOT/'load23/confirmation_prerequisite.json')
    names=set(prerequisite['source_sha256'])|{p for p in git('ls-files').splitlines() if p.endswith('.py') and p.startswith(('fc_out_splitk4/','linear_budget/','load23_scoped/'))}
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(names)}
    if any(hashes[p]!=h for p,h in prerequisite['source_sha256'].items()):raise ValueError('Frozen source changed')
    write(folder/'identity.json',dict(head=head,base=BASE,sources=hashes))
    write(folder/'policy.json',POLICY);write(folder/'prerequisite.json',prerequisite)
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261101')
    telemetry(folder,'before')
    print('START fc_out_splitk4',flush=True)
    with (folder/'console.log').open('w') as log:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'fc_out_splitk4/probe.py'),'--out',str(folder/'probe')],
                              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    write(folder/'worker-exit.json',dict(exit_code=result.returncode));telemetry(folder,'after')
    if result.returncode:raise ValueError('Worker failed: inspect console.log; no retry')
    if git('rev-parse','HEAD')!=head or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Source changed during local probe')
    report=review(folder)
    if report!=read(folder/'probe/report.json'):raise ValueError('Report differs from raw evidence')
    write(folder/'report.json',report);print('DECISION',report['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path);args=p.parse_args()
    if args.review:
        if (args.review/'exit-code.txt').read_text().strip()!='0':raise SystemExit('Run failed; inspect logs')
        if review(args.review)!=read(args.review/'report.json'):raise SystemExit('Raw report mismatch')
        print('FC_OUT_SPLITK4_OFFLINE_CHECK_PASS')
    else:
        folder=create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
        archive=folder.parent/(folder.name+'.tar');code=0
        try:run(folder)
        except Exception as exc:
            code=1;write(folder/'failure.json',dict(decision='STOPPED',error=str(exc),traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            (folder/'exit-code.txt').write_text(str(code)+'\n');set_run_permissions(folder)
            with tarfile.open(archive,'w',dereference=False) as t:t.add(folder,arcname=folder.name)
            archive.chmod(0o777);print('EVIDENCE_TAR',archive,flush=True)
        sys.exit(code)
