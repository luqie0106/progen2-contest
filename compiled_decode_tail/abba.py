"""Frozen four-load A1/C1/C2/A2 session; offline review via --review."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
ORDER = ('A1', 'C1', 'C2', 'A2')
CONFIG = {'order': list(ORDER), 'warmup': 3, 'repeat': 5,
          'gate': 'each load: >=1% combined mean reduction, both paired C means faster, max(C)<min(A)',
          'retry': False, 'official_score': False, 'merge': False}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def check_screen(screen):
    if read(screen/'identity.json')['head'] != '41c9c5bfdb226dc2241620d1b5c0992d8032782c':
        raise ValueError('Unexpected screen execution SHA')
    if read(screen/'report.json')['decision'] != 'GO_FOR_ABBA':
        raise ValueError('Screen did not pass')
    processes = read(screen/'processes.json')
    if [p['stage'] for p in processes] != ['tokens-A', 'tokens-C', 'screen-A', 'screen-C'] or any(p['exit_code'] for p in processes):
        raise ValueError('Screen stages incomplete')
    for path, digest in read(screen/'source-sha256.json').items():
        if sha(ROOT/path) != digest:
            raise ValueError('Previously screened source changed: ' + path)
    cases = read(screen/'cases.json')['loads']
    for name in ('tokens-A','tokens-C'):
        outputs = read(screen/name/'outputs.json')
        if len(outputs) != 4 or any(r['comparison']['same'] != r['comparison']['total'] for r in outputs):
            raise ValueError('Full Token evidence incomplete: '+name)
    a = read(screen/'tokens-A'/'lifecycle.json')
    c = read(screen/'tokens-C'/'lifecycle.json')
    if len(a) != 5 or len(c) != 5 or any(x['outputs'] != y['outputs'] for x,y in zip(a,c)):
        raise ValueError('Lifecycle evidence incomplete')
    reductions = []
    for stage in ('screen-A','screen-C'):
        paths = list((screen/stage/'raw').glob('*/result.json'))
        if len(paths) != 1:
            raise ValueError('Missing unique screen result')
        raw = read(paths[0])
        if raw['status'] != 'completed' or len(raw['loads']) != len(cases):
            raise ValueError('Incomplete screen')
        for index, (case, load) in enumerate(zip(cases, raw['loads'])):
            if load['load_id'] != case['id'] or len(load['runs']) != 5 or any(not r['exact_match'] for r in load['runs']):
                raise ValueError('Screen token or workload mismatch')
            if stage == 'screen-A':
                reductions.append([statistics.mean(r['time_s'] for r in load['runs'])])
            else:
                reductions[index].append(statistics.mean(r['time_s'] for r in load['runs']))
    pct = [100*(1-c/a) for a,c in reductions]
    if not (max(pct) >= 2 and min(pct) > -1):
        raise ValueError('Frozen screen threshold not met')
    return {'screen_head': read(screen/'identity.json')['head'], 'screen_reductions_pct': pct,
            'screen_report_sha256': sha(screen/'report.json'), 'cases_sha256': sha(screen/'cases.json'),
            'native': read(screen/'tokens-C'/'runtime.json')['native'],
            'extension_sha256': read(screen/'tokens-C'/'native-extension.json')['sha256'],
            'runtime': read(screen/'tokens-C'/'runtime.json'),
            'environment': read(screen/'tokens-C'/'environment-before.json')}


def check_runtime(folder, reference):
    runtime = read(folder/'runtime.json')
    ext = read(folder/'native-extension.json')
    env = read(folder/'environment-before.json')
    if runtime['native'] != reference['native'] or ext['sha256'] != reference['extension_sha256']:
        raise ValueError('Native library or extension identity changed')
    for key in ('model_source_sha256','tokenizer_sha256','assets'):
        if runtime[key] != reference['runtime'][key]:
            raise ValueError('Model identity differs: '+key)
    for key in ('torch','hip','arch','precision','tunable','env'):
        if env[key] != reference['environment'][key]:
            raise ValueError('Runtime environment differs: '+key)


def review(out):
    if read(out/'config.json') != CONFIG:
        raise ValueError('ABBA configuration differs')
    processes = read(out/'processes.json')
    if [p['stage'] for p in processes] != list(ORDER) or any(p['exit_code'] for p in processes):
        raise ValueError('Incomplete ABBA workers')
    reference = read(out/'prerequisite.json')
    cases = read(out/'cases.json')['loads']
    by_load = {c['id']: {} for c in cases}
    for stage in ORDER:
        folder = out/stage
        check_runtime(folder, reference)
        paths = list((folder/'raw').glob('*/result.json'))
        if len(paths) != 1:
            raise ValueError('Expected unique result: '+stage)
        raw = read(paths[0])
        if raw['status'] != 'completed' or len(raw['loads']) != len(cases) or raw['git_commit'] != read(out/'identity.json')['head']:
            raise ValueError('Invalid worker Benchmark identity: '+stage)
        if not read(folder/'observed-progression.json'):
            raise ValueError('Missing Graph progression: '+stage)
        if stage.startswith('C'):
            observed = read(folder/'outputs.json')
            for case in cases:
                requests = [r for r in observed if r['load'] == case['id'] and r['phase'] != 'reference']
                if len(requests) != 8:
                    raise ValueError('Missing candidate requests')
                anchor = requests[2]['diagnostics']
                for request in requests[3:]:
                    if any(request['diagnostics'][key] != anchor[key] for key in ('capture_count','kv_pointers')):
                        raise ValueError('Candidate recapture or KV reallocation')
        for case, load in zip(cases, raw['loads']):
            if load['load_id'] != case['id'] or len(load['runs']) != 5 or any(not r['exact_match'] or r['same'] != r['total'] for r in load['runs']):
                raise ValueError('Token or workload mismatch: '+stage)
            samples = [r['time_s'] for r in load['runs']]
            if any(not math.isfinite(v) or v <= 0 for v in samples):
                raise ValueError('Invalid timing')
            by_load[case['id']][stage] = samples
    rows = []
    for load, v in by_load.items():
        a, c = v['A1']+v['A2'], v['C1']+v['C2']
        reduction = 100*(1-statistics.mean(c)/statistics.mean(a))
        mirrored = [statistics.mean(v['C'+i]) < statistics.mean(v['A'+i]) for i in ('1','2')]
        separated = max(c) < min(a)
        rows.append({'load': load, 'raw_seconds': v, 'control_mean_s': statistics.mean(a),
                     'candidate_mean_s': statistics.mean(c), 'reduction_pct': reduction,
                     'mirrored_positive': mirrored, 'samples_separated': separated,
                     'pass': reduction >= 1 and all(mirrored) and separated})
    return {'decision': 'POSITIVE_CANDIDATE' if all(r['pass'] for r in rows) else 'NO_GAIN',
            'loads': rows, 'gate': CONFIG['gate'], 'official_score': 'not measured', 'merge': 'not done'}


def main(out, screen):
    out.mkdir(parents=True, exist_ok=True)
    identity = {'head': git('rev-parse','HEAD'), 'branch': git('branch','--show-current'),
                'tracked_changes': git('status','--porcelain','--untracked-files=no')}
    write(out/'identity.json', identity)
    if identity['branch'] != 'feat/compiled-decode-tail' or identity['tracked_changes']:
        raise ValueError('Expected clean tracked experiment branch')
    prerequisite = check_screen(screen)
    write(out/'prerequisite.json', prerequisite)
    if sha(Path(prerequisite['native']['path'])) != prerequisite['native']['sha256']:
        raise ValueError('Previously verified native library has changed')
    extension_path = Path(read(screen/'tokens-C'/'native-extension.json')['path'])
    if sha(extension_path) != prerequisite['extension_sha256']:
        raise ValueError('Previously verified native extension has changed')
    write(out/'config.json', CONFIG)
    (out/'cases.json').write_bytes((screen/'cases.json').read_bytes())
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    records = []
    for stage in ORDER:
        if git('rev-parse','HEAD') != identity['head'] or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Source changed during ABBA')
        cmd = [sys.executable,'-u',str(ROOT/'compiled_decode_tail/worker.py'), '--out',str(out/stage),
               '--side',stage[0], '--mode','bench']
        print('START',stage,flush=True)
        with (out/(stage+'.log')).open('w') as log:
            done = subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        records.append({'stage':stage,'exit_code':done.returncode,'command':cmd})
        write(out/'processes.json',records)
        print('FINISH',stage,done.returncode,flush=True)
        if done.returncode:
            raise ValueError('Worker failed; no retry: '+stage)
        check_runtime(out/stage, prerequisite)
    result = review(out)
    write(out/'report.json',result)
    print('ABBA',result['decision'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--screen', type=Path)
    parser.add_argument('--review', action='store_true')
    args = parser.parse_args()
    if args.review:
        print(json.dumps(review(args.out), indent=2))
    else:
        if not args.screen:
            parser.error('--screen is required')
        try:
            main(args.out, args.screen)
        except Exception as exc:
            write(args.out/'report.json', {'decision':'BLOCKED','error':str(exc),'traceback':traceback.format_exc()})
            traceback.print_exc()
            sys.exit(1)
