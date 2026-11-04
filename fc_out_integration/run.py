"""Frozen current-integration premerge: complete Tokens, then one ABBA."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'tools')]
from mlp_native_common import write
from run_storage import create_run_dir,set_run_permissions
from linear_budget.run import git,read,telemetry
from load14_multi_token_attention.run import stage_check
from load14_load23_scoped.run import check_captures
from fc_out_full.run import validate_boundary
from fc_out_integration.policy import BASE,DONOR,ORDER,STAGES,POLICY,summarize


def committed_hashes(head,names):
    queries = ''.join(head+':'+p+'\n' for p in names).encode()
    data = io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],input=queries,cwd=ROOT))
    result = {}
    for name in names:
        fields = data.readline().split()
        if len(fields)!=3 or fields[1]!=b'blob':raise ValueError('Missing executed Git source: '+name)
        blob = data.read(int(fields[2]))
        if data.read(1)!=b'\n':raise ValueError('Invalid Git source stream')
        result[name] = hashlib.sha256(blob).hexdigest()
    return result


def source_identity():
    head = git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'):raise ValueError('Tracked changes')
    for ref in (BASE,DONOR):
        subprocess.run(['git','merge-base','--is-ancestor',ref,head],cwd=ROOT,check=True)
    if git('show',BASE+':submission/solution.py').splitlines()[-1] != 'from load14_load23_scoped.solution import Solution':
        raise ValueError('Frozen integration export differs')
    # Every original integration file is frozen except the candidate re-export.
    for row in git('diff','--name-status',BASE,head).splitlines():
        status,name = row.split('\t')
        if (status,name) == ('M','submission/solution.py'):continue
        if status != 'A' or not name.startswith(('fc_out_integration/','fc_out_full/','fc_out_splitk4/','load23_subset/','linear_budget/')):
            raise ValueError('Unrelated integration change: '+row)
    # Donor files, including failed evidence and the accepted kernel, stay intact.
    subprocess.run(['git','diff','--quiet',DONOR,head,'--','fc_out_full','fc_out_splitk4','load23_subset','linear_budget'],cwd=ROOT,check=True)
    prefixes = ('fc_out_integration/','load14_load23_scoped/','load14_multi_token_attention/',
                'multi_token_verification/','cap288_effective_length/','load23_scoped/',
                'load23_attention/','load23_joined/','long_kv_attention/','fc_out_full/',
                'fc_out_splitk4/','load23_subset/')
    names = set(read(ROOT/'fc_out_full/prerequisite.json')['reference_source_sha256'])
    names.update(p for p in git('ls-files').splitlines() if p.startswith(prefixes) and p.endswith(('.py','.cpp','.json')))
    names.update(('submission/solution.py','public_test.py','public_test_data/public_cases.json',
                  'tools/benchmark_inference.py','tools/multi_token_full.py','tools/run_storage.py'))
    return dict(head=head,base=BASE,donor=DONOR,
                sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in names if (ROOT/p).is_file()})


def runtime_identity(path,pre):
    runtime = read(path/'runtime.json'); expected = pre['runtime_identity']
    for key in ('assets','tokenizer_sha256','model_source_sha256'):
        if runtime[key] != expected['runtime'][key]:raise ValueError('Accepted local model identity differs: '+key)
    if runtime['native_sha256'] != expected['extension_sha256']:raise ValueError('Accepted native extension differs; inspect binary')
    environments = [read(path/name) for name in ('environment-before.json','environment-after.json','extended-environment-after.json')]
    for index,env in enumerate(environments):
        if any(env[k] != value for k,value in expected['environment'].items() if index or k!='loaded_libraries'):
            raise ValueError('Accepted runtime environment differs')
    return {k:runtime[k] for k in ('assets','tokenizer_sha256','model_source_sha256','native_sha256','triton_version')}


def check_stage(folder,stage,pre,cases):
    path = folder/stage; mode = 'tokens' if stage.startswith('tokens') else 'bench'
    arm = stage[-1] if mode=='tokens' else stage[0]
    if read(folder/(stage+'-exit.json'))['exit_code'] != 0:raise ValueError('Worker failed')
    raw = stage_check(path,mode,'candidate',cases)
    check_captures(path,'candidate') # Same accepted Joined/Attention in both arms.
    identity = runtime_identity(path,pre)
    reference = runtime_identity(folder/'tokens-A',pre)
    if identity != reference:raise ValueError('A/B runtime differs')
    runtime = read(path/'runtime.json'); meta = runtime['metadata']
    target = 'load14_load23_scoped' if arm=='A' else 'submission'
    if Path(runtime['entry']).name != target:raise ValueError('Wrong actual submission')
    if (meta['joined_shapes'] != [[4,544],[8,288]] or meta['multi_token_requests'] != [[1,256],[4,64]]
            or meta['cap288_effective_batches'] != [1,4,8]):raise ValueError('Existing integration routes changed')
    if (meta.get('fc_out_experiment') == 'current-integration-splitk4') != (arm=='B'):raise ValueError('Wrong candidate class')
    routes = read(path/'fc-routes.json')
    if not {(1,32,256),(8,32,256),(4,32,512)}.issubset({(r['batch'],r['prefix'],r['generated']) for r in routes}):
        raise ValueError('Missing single-step public capture evidence')
    for r in routes:
        active = arm=='B' and [r['batch'],r['prefix'],r['generated']] in POLICY['requests']
        if r['enabled'] != active or r['fc_calls'] != dict(native=0 if active else 108,splitk4=108 if active else 0):
            raise ValueError('Wrong actual fc_out route/call counts')
    if arm=='B':
        kernels = read(path/'candidate-kernels.json')
        if set(kernels) != {'4','8'}:raise ValueError('Missing fixed specialization')
        for batch,roles in pre['candidate_kernels'].items():
            for role,digest in roles.items():
                item = kernels[batch][role].get('hsaco')
                if not item or item['sha256'] != digest:raise ValueError('Local accepted binary differs; inspect, do not retry')
                binary = (path/item['file']).resolve()
                if not binary.is_relative_to(path.resolve()) or hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
                    raise ValueError('Actual saved binary differs')
    if mode=='tokens':
        validate_boundary(read(path/'boundary.json'),arm,read(folder/'tokens-A/boundary.json'))
    else:
        engineering = read(path/'engineering.json')
        if any(not isinstance(v,int) or v<0 for v in engineering['memory'].values()):raise ValueError('Invalid memory evidence')
        xs = engineering['steady_allocate']['samples_ns']
        if len(xs)!=21 or any(not math.isfinite(x) or x<=0 for x in xs) or statistics.median(xs)!=engineering['steady_allocate']['median_ns']:
            raise ValueError('Invalid dispatch measurements')
    return raw


def review(folder):
    if read(folder/'policy.json') != POLICY:raise ValueError('Frozen policy differs')
    identity = read(folder/'identity.json')
    if (identity['base'],identity['donor']) != (BASE,DONOR):raise ValueError('Wrong tested integration/donor')
    # Compare executed sources with their Git blobs, independent of Windows CRLF.
    if committed_hashes(identity['head'],identity['sources']) != identity['sources']:
        raise ValueError('Executed source differs from recorded Git commit')
    pre = read(folder/'prerequisite.json')
    if pre != read(ROOT/'fc_out_full/prerequisite.json'):raise ValueError('Local numeric prerequisite differs')
    cases = read(folder/'cases.json')['loads']
    if cases != read(ROOT/'public_test_data/public_cases.json')['loads']:raise ValueError('Public workloads differ')
    raws = {stage:check_stage(folder,stage,pre,cases) for stage in STAGES}
    samples = {c['id']:{s:[r['time_s'] for r in raws[s]['loads'][i]['runs']] for s in ORDER} for i,c in enumerate(cases)}
    result = summarize(samples)
    result['engineering'] = {s:read(folder/s/'engineering.json') for s in ORDER}
    result['engineering_acceptance'] = 'REQUIRES_REVIEW'
    return result


def run(folder):
    identity = source_identity(); head = identity['head']
    write(folder/'identity.json',identity); write(folder/'policy.json',POLICY)
    pre = read(ROOT/'fc_out_full/prerequisite.json'); write(folder/'prerequisite.json',pre)
    native_path = os.environ.get('PROGEN_MLP_NATIVE_SO')
    if not native_path:
        raise ValueError('Set PROGEN_MLP_NATIVE_SO to the previously accepted extension')
    native_path = Path(native_path).resolve(strict=True)
    if hashlib.sha256(native_path.read_bytes()).hexdigest() != pre['runtime_identity']['extension_sha256']:
        raise ValueError('Pinned extension differs from the accepted SHA-256')
    expected = dict(pre['reference_source_sha256'],**{'fc_out_splitk4/kernel.py':pre['kernel_source_sha256']})
    if any(identity['sources'][name] != digest for name,digest in expected.items()):raise ValueError('Reused local computation source differs')
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(folder/'cases.json')['loads']
    env = dict(os.environ,PROGEN_MLP_NATIVE_SO=str(native_path),
               CAP288_EFFECTIVE_RUN=str(folder),CAP288_EFFECTIVE_BATCHES='1,4,8',
               PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',PROGEN_QK_JOINT_ROPE='1',
               PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261103',TRITON_CACHE_DIR=str(folder/'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(folder/'inductor'))
    for stage in STAGES:
        if git('rev-parse','HEAD') != head or git('status','--porcelain','--untracked-files=no'):raise ValueError('Source changed')
        arm = stage[-1] if stage.startswith('tokens') else stage[0]
        mode = 'tokens' if stage.startswith('tokens') else 'bench'
        telemetry(folder,stage+'-before'); print('START',stage,flush=True)
        with (folder/(stage+'.log')).open('w') as log:
            process = subprocess.run([sys.executable,'-u',str(ROOT/'fc_out_integration/worker.py'),
                                      '--out',str(folder/stage),'--arm',arm,'--mode',mode],cwd=ROOT,env=env,
                                     stdout=log,stderr=subprocess.STDOUT)
        write(folder/(stage+'-exit.json'),dict(exit_code=process.returncode)); telemetry(folder,stage+'-after')
        print('FINISH',stage,process.returncode,flush=True)
        if process.returncode:raise ValueError('Worker failed: '+stage+'; inspect log, no automatic retry')
        check_stage(folder,stage,pre,cases)
    result = review(folder); write(folder/'report.json',result)
    print('DECISION',result['decision'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(); p.add_argument('--review',type=Path); args = p.parse_args()
    if args.review:
        if (args.review/'exit-code.txt').read_text().strip()!='0':raise SystemExit('Failed run; inspect saved evidence')
        if review(args.review) != read(args.review/'report.json'):raise SystemExit('Report differs from raw evidence')
        print('CURRENT_INTEGRATION_OFFLINE_CHECK_PASS')
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
        print('RESULT_DIRECTORY',folder,flush=True); archive = folder.parent/(folder.name+'.tar'); code = 0
        try:run(folder)
        except BaseException as exc:
            code = 1; write(folder/'failure.json',dict(decision='STOPPED',error=str(exc),traceback=traceback.format_exc())); traceback.print_exc()
        finally:
            (folder/'exit-code.txt').write_text(str(code)+'\n'); set_run_permissions(folder)
            with tarfile.open(archive,'w',dereference=False) as t:t.add(folder,arcname=folder.name)
            archive.chmod(0o777); print('EVIDENCE_TAR',archive,flush=True)
        sys.exit(code)
