"""Full Token gate and four-load A1/B1/B2/A2 combination screen."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = '3321e466a48562fc950f95c0ad7b91ebb06f97cc'
ORDER = ('A1', 'B1', 'B2', 'A2')
POLICY = {'order': list(ORDER), 'warmup': 3, 'repeat': 5,
          'rule': 'sum of four candidate means < control; no load regression >=1%; all correctness gates pass',
          'retries': False, 'merge': False}
sys.path.insert(0, str(ROOT/'tools'))
from full_step_graph_common import check_progress


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_stage(out, stage, cases, reference=None):
    folder = out/stage
    candidate = stage in ('tokens-C', 'B1', 'B2')
    runtime = read(folder/'runtime.json')
    env = read(folder/'environment-before.json')
    extension = read(folder/'native-extension.json')
    if reference:
        r0, e0, x0 = reference
        if runtime['native'] != r0['native'] or extension['sha256'] != x0['sha256']:
            raise ValueError('Native library or extension identity differs')
        if any(runtime[k] != r0[k] for k in ('assets','tokenizer_sha256','model_source_sha256')):
            raise ValueError('Model identity differs')
        if any(env[k] != e0[k] for k in ('torch','hip','arch','precision','tunable','env')):
            raise ValueError('Runtime environment differs')
    progression = read(folder/'observed-progression.json')
    if not progression:
        raise ValueError('Missing Graph progression')
    for d in progression:
        request = d['request']
        check_progress(d, 'C', request['batch'], request['prefix'], request['generated'])
    if candidate:
        metadata = runtime['metadata']
        if metadata.get('combination') != 'rope-direct-kv-plus-compiled-tail' or not metadata.get('merged_qkv_mlp_gemm'):
            raise ValueError('Combined candidate metadata missing')
        captures = read(folder/'capture-paths.json')
        if not captures or any(x['rope_cache'] != 108 or x['compiled_tail'] != 104 for x in captures):
            raise ValueError('Both paths were not observed in graph captures')
    if stage.startswith('tokens-'):
        rows = read(folder/'outputs.json')
        if len(rows) != 4:
            raise ValueError('Incomplete full-token outputs')
        for row, case in zip(rows, cases):
            if row['load'] != case['id'] or row['outputs'] != case['reference_outputs']:
                raise ValueError('Full-token mismatch')
        if len(read(folder/'lifecycle.json')) != 5:
            raise ValueError('Incomplete lifecycle')
        return runtime, env, extension
    paths = list((folder/'raw').glob('*/result.json'))
    if len(paths) != 1:
        raise ValueError('Expected one benchmark result')
    raw = read(paths[0])
    if raw['git_commit'] != read(out/'identity.json')['head'] or raw['status'] != 'completed' or len(raw['loads']) != 4:
        raise ValueError('Benchmark identity or completion mismatch')
    if candidate:
        recording = raw['compile_recording']
        measured = [x for x in recording['calls'] if x['phase'] == 'measured']
        warmups = [x for x in recording['calls'] if x['phase'] == 'warmup']
        if (not recording['available'] or len(measured) != 20 or len(warmups) != 12
                or not any(x['new_backend_invocations'] > 0 for x in warmups)
                or any(x['new_backend_invocations'] != 0 for x in measured)):
            raise ValueError('Compile observation unavailable or backend invoked during measured generation')
        requests = read(folder/'outputs.json')
        for case in cases:
            rows = [r for r in requests if r['load'] == case['id'] and r['phase'] != 'reference']
            if len(rows) != 8:
                raise ValueError('Incomplete candidate benchmark requests')
            anchor = rows[2]['diagnostics']
            if any(any(r['diagnostics'][k] != anchor[k] for k in ('capture_count','kv_pointers')) for r in rows[3:]):
                raise ValueError('Measured recapture or KV reallocation')
    for case, row in zip(cases, raw['loads']):
        if row['load_id'] != case['id'] or len(row['runs']) != 5 or any(not r['exact_match'] or r['same'] != r['total'] for r in row['runs']):
            raise ValueError('Incomplete or incorrect benchmark outputs')
        if any(not math.isfinite(r['time_s']) or r['time_s'] <= 0 for r in row['runs']):
            raise ValueError('Invalid timing')
    return raw


def review(out):
    if read(out/'policy.json') != POLICY:
        raise ValueError('Policy differs')
    processes = read(out/'processes.json')
    if [p['stage'] for p in processes] != ['tokens-A','tokens-C',*ORDER] or any(p['exit_code'] for p in processes):
        raise ValueError('Incomplete stages')
    cases = read(out/'cases.json')['loads']
    ref = validate_stage(out, 'tokens-A', cases)
    validate_stage(out, 'tokens-C', cases, ref)
    a, b = (read(out/name/'lifecycle.json') for name in ('tokens-A','tokens-C'))
    if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
        raise ValueError('Lifecycle mismatch')
    times = {case['id']: {} for case in cases}
    for stage in ORDER:
        raw = validate_stage(out,stage,cases,ref)
        for case,row in zip(cases,raw['loads']):
            times[case['id']][stage] = [r['time_s'] for r in row['runs']]
    rows = []
    for load, values in times.items():
        a = statistics.mean(values['A1']+values['A2'])
        b = statistics.mean(values['B1']+values['B2'])
        rows.append({'load': load, 'control_mean_s': a, 'candidate_mean_s': b,
                     'reduction_pct': 100*(1-b/a), 'raw_seconds': values})
    a_total = sum(r['control_mean_s'] for r in rows)
    b_total = sum(r['candidate_mean_s'] for r in rows)
    positive = b_total < a_total and all(r['reduction_pct'] > -1 for r in rows)
    return {'decision': 'POSITIVE_CANDIDATE' if positive else 'NO_GAIN', 'loads': rows,
            'control_total_s': a_total, 'candidate_total_s': b_total,
            'total_reduction_pct': 100*(1-b_total/a_total),
            'rule': POLICY['rule'], 'scope': 'single mirrored full-generation screen, not official score',
            'integration_merge': 'not done'}


def main(out, reuse_tokens=None):
    out.mkdir(parents=True, exist_ok=True)
    identity = {'head':git('rev-parse','HEAD'), 'branch':git('branch','--show-current'),
                'tracked_changes':git('status','--porcelain','--untracked-files=no')}
    write(out/'identity.json',identity)
    if identity['branch'] != 'exp/graph-dataflow-compiled-tail' or identity['tracked_changes']:
        raise ValueError('Expected clean tracked combination branch')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=ROOT,check=True)
    paths = ['graph_dataflow_compiled_tail/solution.py','graph_dataflow_compiled_tail/worker.py',
             'graph_dataflow_compiled_tail/screen.py','graph_dataflow_fusion/solution.py',
             'graph_dataflow_fusion/kernel.py','compiled_decode_tail/probe.py',
             'cross_module_gemm/solution.py','cross_module_gemm/core.py','full_step_graph/solution.py']
    write(out/'source-sha256.json',{p:sha(ROOT/p) for p in paths})
    write(out/'policy.json', POLICY)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(out/'cases.json')['loads']
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    records = []; ref = None
    if reuse_tokens is not None:
        previous = reuse_tokens.resolve()
        old_identity = read(previous/'identity.json')
        if (old_identity['head'] != '00640e44f09e60e3236a78094a477cf8483d5f7d'
                or old_identity['tracked_changes'] or (previous/'cases.json').read_bytes() != (out/'cases.json').read_bytes()):
            raise ValueError('Unexpected saved Token evidence identity')
        old_processes = read(previous/'processes.json')
        if [p['stage'] for p in old_processes[:2]] != ['tokens-A','tokens-C'] or any(p['exit_code'] for p in old_processes[:2]):
            raise ValueError('Saved Token stages did not pass')
        compute = ['graph_dataflow_compiled_tail/solution.py', 'graph_dataflow_fusion',
                   'compiled_decode_tail/probe.py', 'cross_module_gemm', 'full_step_graph',
                   'mlp_block_dispatch', 'mlp_native', 'mlp_fusion', 'qk_joint_rope',
                   'qkv_grouped', 'attention_rope_layout', 'rope_expanded', 'rope_cache',
                   'progen2/models', 'baseline/solution.py', 'public_test.py']
        subprocess.run(['git','diff','--quiet',old_identity['head'],identity['head'],'--',*compute],
                       cwd=ROOT,check=True)
        ref = validate_stage(previous,'tokens-A',cases)
        validate_stage(previous,'tokens-C',cases,ref)
        a,b = (read(previous/name/'lifecycle.json') for name in ('tokens-A','tokens-C'))
        if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
            raise ValueError('Saved lifecycle mismatch')
        runtime, _, extension = ref
        if sha(Path(runtime['native']['path'])) != runtime['native']['sha256'] or sha(Path(extension['path'])) != extension['sha256']:
            raise ValueError('Saved native libraries differ on disk')
        for name in ('tokens-A','tokens-C'):
            shutil.copytree(previous/name, out/name)
            shutil.copyfile(previous/(name+'.log'),out/(name+'.log'))
            records.append({'stage':name,'exit_code':0,'reused_from':str(previous/name),
                            'execution_head':old_identity['head']})
        write(out/'token-reuse.json', {'source':str(previous), 'execution_head':old_identity['head'],
              'report_sha256':sha(previous/'report.json'), 'computation_paths_unchanged':compute})
        write(out/'processes.json',records)
        print('REUSED_FULL_TOKENS',str(previous),flush=True)
    for stage in (list(ORDER) if reuse_tokens is not None else ['tokens-A','tokens-C',*ORDER]):
        if git('rev-parse','HEAD') != identity['head'] or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Tracked source changed during session')
        mode = 'tokens' if stage.startswith('tokens-') else 'bench'
        side = 'A' if stage in ('tokens-A','A1','A2') else 'C'
        cmd = [sys.executable,'-u',str(ROOT/'graph_dataflow_compiled_tail/worker.py'),
               '--out',str(out/stage),'--side',side,'--mode',mode]
        print('START',stage,flush=True)
        with (out/(stage+'.log')).open('w') as log:
            completed = subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        records.append({'stage':stage,'exit_code':completed.returncode,'command':cmd})
        write(out/'processes.json',records)
        print('FINISH',stage,completed.returncode,flush=True)
        if completed.returncode:
            raise ValueError('Worker failed, no retry: '+stage)
        result = validate_stage(out,stage,cases,ref)
        if ref is None:
            ref = result
        if stage == 'tokens-C':
            a, b = (read(out/name/'lifecycle.json') for name in ('tokens-A','tokens-C'))
            if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
                raise ValueError('Lifecycle mismatch')
    report = review(out)
    write(out/'report.json',report)
    print('COMBINATION_SCREEN',report['decision'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--review',action='store_true')
    p.add_argument('--reuse-tokens',type=Path)
    args=p.parse_args()
    if args.review:
        print(json.dumps(review(args.out),indent=2))
    else:
        try:
            main(args.out,args.reuse_tokens)
        except Exception as exc:
            write(args.out/'report.json',{'decision':'BLOCKED','error':str(exc),'traceback':traceback.format_exc()})
            traceback.print_exc()
            sys.exit(1)
