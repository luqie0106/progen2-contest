"""New full-model candidate: reuse the original benchmark and numeric workers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from run_storage import create_run_dir,set_run_permissions
from linear_budget.probe import write
from linear_budget.run import git,read,telemetry
from load23.confirm import runtime_identity
from long_kv_attention.run_screen import stage_check
from fc_out_full.policy import BASE,ORDER,POLICY,summarize


def validate_boundary(boundary,arm,reference):
    from full_step_graph_common import check_progress
    expected=[(4,32,512),(4,512,32),(4,32,512),(8,32,256),(8,33,255),(8,32,256)]
    if [(r['batch'],r['prefix'],r['generated']) for r in boundary]!=expected:raise ValueError('Incomplete same-capacity boundaries')
    for r in boundary:check_progress(r['diagnostics'],'C',r['batch'],r['prefix'],r['generated'])
    for offset in (0,3):
        group=boundary[offset:offset+3]
        if any(r['diagnostics']['kv_pointers']!=group[0]['diagnostics']['kv_pointers'] for r in group[1:]):
            raise ValueError('Same-capacity routing reallocated KV')
        counts=[r['diagnostics']['capture_count'] for r in group]
        expected_counts=[counts[0]]*3 if arm=='A' else [counts[0],counts[0]+1,counts[0]+2]
        if counts!=expected_counts:raise ValueError('Wrong Graph invalidation across same-capacity route switch')
        if group[0]['outputs']!=group[2]['outputs']:raise ValueError('Boundary request state leak')
    if [r['outputs'] for r in boundary]!=[r['outputs'] for r in reference]:raise ValueError('Boundary outputs differ from A')


def check_stage(folder,stage,pre,cases):
    mode='tokens' if stage.startswith('tokens-') else 'bench'
    arm=stage[-1] if mode=='tokens' else stage[0]
    path=folder/stage
    result=stage_check(path,mode,'candidate',cases)
    if runtime_identity(path)!=pre['runtime_identity']:raise ValueError('Actual runtime/model/native identity differs: '+stage)
    if read(path/'runtime.json')['metadata'].get('load23_variant')!=dict(A=None,B='subset',C='fc_out_full')[arm]:
        raise ValueError('Wrong loaded candidate arm')
    if read(folder/(stage+'-exit.json'))['exit_code']!=0:raise ValueError('Worker failed')
    routes=read(path/'routes.json')
    required={(1,32,256),(8,32,256),(4,32,512),(4,512,64)}
    if not required.issubset({(r['batch'],r['prefix'],r['generated']) for r in routes}):raise ValueError('Missing public request dispatch')
    allowed={tuple(r) for r in POLICY['authorized_requests']}
    for r in routes:
        active=arm!='A' and (r['batch'],r['prefix'],r['generated']) in allowed
        new=arm=='C' and active
        if (r['load23_enabled'],r['fc_out_enabled'])!=(active,new):raise ValueError('Incorrect recorded request routes')
        if r['fc_calls']!=dict(native=0 if new else 108,splitk4=108 if new else 0):raise ValueError('Wrong actual fc_out calls')
    if arm=='C':
        kernels=read(path/'candidate-kernels.json')
        if set(kernels)!={'4','8'}:raise ValueError('Missing compiled candidate specialization')
        for batch,roles in pre['candidate_kernels'].items():
            for role,expected in roles.items():
                item=kernels[batch][role].get('hsaco')
                if not item or item['sha256']!=expected:
                    raise ValueError('Candidate binary identity differs from local gate; inspect, do not assume algorithm changed')
                binary=(path/item['file']).resolve()
                if not binary.is_relative_to(path.resolve()) or hashlib.sha256(binary.read_bytes()).hexdigest()!=expected:
                    raise ValueError('Actual candidate binary artifact differs')
    if mode=='tokens':
        boundary=read(path/'boundary.json')
        reference=read(folder/'tokens-A/boundary.json')
        validate_boundary(boundary,arm,reference)
        after=read(path/'boundary-environment-after.json')
        if any(after[k]!=v for k,v in pre['runtime_identity']['environment'].items()):
            raise ValueError('Runtime environment changed during additional boundary checks')
    else:
        engineering=read(path/'engineering.json')
        if any(not isinstance(v,int) or v<0 for k,v in engineering['memory'].items() if k.endswith('_bytes')):
            raise ValueError('Invalid memory measurements')
        xs=engineering['steady_allocate']['samples_ns']
        if len(xs)!=21 or any(not math.isfinite(x) or x<=0 for x in xs) or statistics.median(xs)!=engineering['steady_allocate']['median_ns']:
            raise ValueError('Invalid engineering probe samples')
    return result


def review(folder):
    if read(folder/'policy.json')!=POLICY:raise ValueError('Saved full-model policy differs')
    pre=read(folder/'prerequisite.json');cases=read(folder/'cases.json')['loads']
    for stage in ('tokens-A','tokens-B','tokens-C',*ORDER):check_stage(folder,stage,pre,cases)
    for arm in ('B','C'):
        if [r['outputs'] for r in read(folder/('tokens-'+arm)/'lifecycle.json')]!=[r['outputs'] for r in read(folder/'tokens-A/lifecycle.json')]:
            raise ValueError('NUMERICAL_FAILURE: original lifecycle differs')
    raws={s:check_stage(folder,s,pre,cases) for s in ORDER}
    samples={c['id']:{s:[r['time_s'] for r in raws[s]['loads'][i]['runs']] for s in ORDER} for i,c in enumerate(cases)}
    result=summarize(samples)
    result['engineering']={s:read(folder/s/'engineering.json') for s in ORDER}
    return result


def run(folder):
    head=git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'):raise ValueError('Tracked changes')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT,check=True)
    if any(not p.startswith(('fc_out_full/','load23_subset/')) for p in git('diff','--name-only',BASE,head).splitlines()):
        raise ValueError('Original computation or frozen local probe changed')
    pre=read(ROOT/'fc_out_full/prerequisite.json')
    names=set(pre['reference_source_sha256'])|{'fc_out_splitk4/kernel.py'}|{p for p in git('ls-files').splitlines() if p.endswith('.py') and p.startswith(('fc_out_full/','load23_subset/'))}
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in names}
    expected=dict(pre['reference_source_sha256'],**{'fc_out_splitk4/kernel.py':pre['kernel_source_sha256']})
    if any(hashes[p]!=h for p,h in expected.items()):raise ValueError('Local accepted computation source changed')
    write(folder/'identity.json',dict(head=head,base=BASE,sources=hashes))
    write(folder/'policy.json',POLICY);write(folder/'prerequisite.json',pre)
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases=read(folder/'cases.json')['loads']
    env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261101')
    for stage in ('tokens-A','tokens-B','tokens-C',*ORDER):
        if git('rev-parse','HEAD')!=head or git('status','--porcelain','--untracked-files=no'):raise ValueError('Source changed')
        mode='tokens' if stage.startswith('tokens-') else 'bench';arm=stage[-1] if mode=='tokens' else stage[0]
        telemetry(folder,stage+'-before');print('START',stage,flush=True)
        with (folder/(stage+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',str(ROOT/'fc_out_full/worker.py'),'--arm',arm,'--mode',mode,'--out',str(folder/stage)],
                             cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/(stage+'-exit.json'),dict(exit_code=r.returncode));telemetry(folder,stage+'-after')
        print('FINISH',stage,r.returncode,flush=True)
        if r.returncode:raise ValueError('Worker failed: inspect '+stage+'.log; no retry')
        check_stage(folder,stage,pre,cases)
    result=review(folder);write(folder/'report.json',result);print('DECISION',result['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path);args=p.parse_args()
    if args.review:
        if (args.review/'exit-code.txt').read_text().strip()!='0':raise SystemExit('Run failed; inspect logs')
        if review(args.review)!=read(args.review/'report.json'):raise SystemExit('Report differs from raw evidence')
        print('FC_OUT_FULL_OFFLINE_CHECK_PASS')
    else:
        folder=create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT);archive=folder.parent/(folder.name+'.tar');code=0
        try:run(folder)
        except Exception as exc:
            code=1;write(folder/'failure.json',dict(decision='STOPPED',error=str(exc),traceback=traceback.format_exc()));traceback.print_exc()
        finally:
            (folder/'exit-code.txt').write_text(str(code)+'\n');set_run_permissions(folder)
            with tarfile.open(archive,'w',dereference=False) as t:t.add(folder,arcname=folder.name)
            archive.chmod(0o777);print('EVIDENCE_TAR',archive,flush=True)
        sys.exit(code)
