"""Single three-arm confirmation, packaging raw evidence on success or failure."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from run_storage import create_run_dir, set_run_permissions
from load23.policy import BASE
from load23.confirm_policy import ORDER, POLICY, summarize_confirmation
from load23.run import read, write, git
from long_kv_attention.run_screen import stage_check


def runtime_identity(folder):
    runtime = read(folder/'runtime.json')
    before, after = (read(folder/p) for p in ('environment-before.json','environment-after.json'))
    keys = ('torch','hip','arch','precision','tunable','loaded_libraries')
    if any(before[k] != after[k] for k in keys if k != 'loaded_libraries'):
        raise ValueError('Runtime flags changed within worker')
    return dict(runtime={k:runtime[k] for k in ('assets','tokenizer_sha256','model_source_sha256','native')},
                environment={k:after[k] for k in keys},
                extension_sha256=read(folder/'native-extension.json')['sha256'])


def review(folder, candidate='combined'):
    if candidate == 'scoped':
        from load23.scoped_policy import POLICY as policy, summarize_scoped as summarize
    else:
        policy, summarize = POLICY, summarize_confirmation
    if read(folder/'policy.json') != policy:
        raise ValueError('Saved confirmation policy differs from frozen policy')
    cases = read(folder/'cases.json')['loads']
    expected = read(folder/'prerequisite.json')['runtime_identity']
    for stage in ('tokens-A','tokens-T','tokens-C',*ORDER):
        mode = 'tokens' if stage.startswith('tokens-') else 'bench'
        stage_check(folder/stage, mode, 'candidate', cases)
        if runtime_identity(folder/stage) != expected:
            raise ValueError('Runtime/native/model identity differs from accepted evidence: '+stage)
        if read(folder/(stage+'-exit.json'))['exit_code'] != 0:
            raise ValueError('Worker failure: '+stage)
        arm = stage[-1] if mode == 'tokens' else stage[0]
        variant = read(folder/stage/'runtime.json')['metadata'].get('load23_variant')
        if variant != dict(A=None,T='attention',C=candidate)[arm]:
            raise ValueError('Incorrect actual arm: '+stage)
        if arm == 'C' and read(folder/stage/'runtime.json')['metadata'].get('workers') != 168:
            raise ValueError('Combination did not install ordinary F168 projection')
    if candidate == 'scoped':
        from load23_scoped.config import JOINED_SHAPES
        for stage in ('tokens-C','C1','C2'):
            routes = read(folder/stage/'scoped-routes.json')
            shapes = {tuple(r['shape']) for r in routes}
            if not {(1,288),(8,288),(4,544),(4,576)}.issubset(shapes):
                raise ValueError('Missing public-shape scoped dispatch evidence')
            if any(r['route'] != ('F168' if tuple(r['shape']) in JOINED_SHAPES else 'original') for r in routes):
                raise ValueError('Incorrect recorded scoped dispatch')
    reference = read(folder/'tokens-A/lifecycle.json')
    for arm in ('T','C'):
        candidate = read(folder/('tokens-'+arm)/'lifecycle.json')
        if [r['outputs'] for r in candidate] != [r['outputs'] for r in reference]:
            raise ValueError('NUMERICAL_FAILURE: lifecycle differs')
    raw = {s:stage_check(folder/s, 'bench', 'candidate', cases) for s in ORDER}
    samples = {c['id']:{s:[r['time_s'] for r in raw[s]['loads'][i]['runs']] for s in ORDER}
               for i,c in enumerate(cases)}
    report = summarize(samples)
    if candidate == 'scoped':
        import math
        import statistics
        measurements = {s:read(folder/s/'engineering.json') for s in ORDER}
        for stage,record in measurements.items():
            if any(not isinstance(v,int) or v < 0 for k,v in record['memory'].items() if k.endswith('_bytes')):
                raise ValueError('Invalid memory observations: '+stage)
            xs = record['steady_allocate']['ns_per_call']
            if len(xs) != 21 or any(not math.isfinite(x) or x <= 0 for x in xs):
                raise ValueError('Invalid engineering timing: '+stage)
            if statistics.median(xs) != record['steady_allocate']['median_ns']:
                raise ValueError('Engineering median mismatch: '+stage)
        report['engineering'] = measurements
    return report


def run(folder, candidate='combined'):
    if candidate == 'scoped':
        from load23.scoped_policy import POLICY as policy
    else:
        policy = POLICY
    prerequisite = read(ROOT/'load23/confirmation_prerequisite.json')
    write(folder/'prerequisite.json', prerequisite)
    write(folder/'policy.json', policy)
    head = git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'): raise ValueError('Tracked workspace changes')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT,check=True)
    changes = git('diff','--name-only',BASE,head).splitlines()
    if any(not p.startswith(('load23/','load23_attention/','load23_joined/','load23_combined/','load23_scoped/','persistent_decode/')) for p in changes):
        raise ValueError('Frozen integration control changed')
    hashes = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in prerequisite['source_sha256']}
    if hashes != prerequisite['source_sha256']:
        raise ValueError('Accepted computation source changed; local evidence cannot be reused')
    extra = [p for p in git('ls-files').splitlines() if p.endswith('.py') and p.startswith(('load23/','load23_combined/','load23_scoped/'))]
    hashes.update({p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in extra})
    write(folder/'identity.json',dict(head=head,base=BASE,sources=hashes,candidate=candidate,local_evidence_reused=True))
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    env = dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261101')
    for stage in ('tokens-A','tokens-T','tokens-C',*ORDER):
        if git('rev-parse','HEAD') != head or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Sources changed during confirmation')
        mode = 'tokens' if stage.startswith('tokens-') else 'bench'
        arm = stage[-1] if mode == 'tokens' else stage[0]
        variant = candidate if arm == 'C' else 'attention'
        command = [sys.executable,'-u',str(ROOT/'load23/worker.py'),'--out',str(folder/stage),
                   '--variant',variant,'--side','A' if arm=='A' else 'B','--mode',mode]
        if candidate == 'scoped' and mode == 'bench': command.append('--engineering')
        print('START',stage,flush=True)
        with (folder/(stage+'.log')).open('w') as log:
            result = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/(stage+'-exit.json'),dict(exit_code=result.returncode))
        print('FINISH',stage,result.returncode,flush=True)
        if result.returncode: raise ValueError('Worker failed: '+stage+'; inspect its log')
        stage_check(folder/stage,mode,'candidate',read(folder/'cases.json')['loads'])
        if runtime_identity(folder/stage) != prerequisite['runtime_identity']:
            raise ValueError('Runtime/model/native differs from prerequisite; inspect rather than retry')
    report = review(folder,candidate)
    write(folder/'report.json',report)
    print('DECISION',report['decision'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--review',type=Path)
    parser.add_argument('--candidate',choices=('combined','scoped'),default='combined')
    args = parser.parse_args()
    if args.review:
        if (args.review/'exit-code.txt').read_text().strip() != '0': raise SystemExit('Run failed; inspect logs')
        if review(args.review,args.candidate) != read(args.review/'report.json'): raise SystemExit('Report differs from raw data')
        print('CONFIRMATION_OFFLINE_CHECK_PASS')
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
        archive = folder.parent/(folder.name+'.tar')
        code = 0
        try: run(folder,args.candidate)
        except Exception as exc:
            code = 1
            write(folder/'failure.json',dict(decision='STOPPED',error=str(exc),traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            (folder/'exit-code.txt').write_text(str(code)+'\n')
            set_run_permissions(folder)
            with tarfile.open(archive,'w',dereference=False) as tar: tar.add(folder,arcname=folder.name)
            archive.chmod(0o777)
            print('EVIDENCE_TAR',archive,flush=True)
        sys.exit(code)
