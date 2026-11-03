"""Fresh token/lifecycle gate followed by one frozen four-load ABBA."""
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
BASE = '4e0200a979a5aa45633d5a60180628e131ace8eb'
ORDER = ('A1', 'B1', 'B2', 'A2')
POLICY = {'order': list(ORDER), 'warmup': 3, 'repeat': 5,
          'rule': 'each load >=1% reduction in pooled median, both paired medians lower, max(B)<min(A)',
          'retries': False}

def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')

def read(path):
    return json.loads(path.read_text())

def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

def execution_risks(paths):
    return sorted(p for p in paths if Path(p).suffix in ('.py', '.pyc', '.so', '.pyd', '.pth'))

def untracked_execution_files():
    raw = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z'], cwd=ROOT)
    return execution_risks(os.fsdecode(p) for p in raw.split(b'\0') if p)

def validate_stage(out, name, cases, reference=None):
    folder = out / name
    runtime = read(folder / 'runtime.json')
    env = read(folder / 'environment-before.json')
    extension = read(folder / 'native-extension.json')
    if reference:
        r, e, x = reference
        if runtime['native'] != r['native'] or extension['sha256'] != x['sha256']:
            raise ValueError('Native library identity differs')
        if any(runtime[k] != r[k] for k in ('assets', 'tokenizer_sha256', 'model_source_sha256')):
            raise ValueError('Model identity differs')
        if any(env[k] != e[k] for k in ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries')):
            raise ValueError('Runtime environment differs')
    paths = read(folder / 'capture-paths.json')
    if not paths or any(p['counts'] != {'_joined_projection': 108, '_rope_cache': 108, '_compiled_tail': 104} for p in paths):
        raise ValueError('Missing Graph path evidence')
    if name.startswith('tokens-'):
        rows = read(folder / 'outputs.json')
        if len(rows) != 4 or any(row['load'] != case['id'] or row['outputs'] != case['reference_outputs'] for row, case in zip(rows, cases)):
            raise ValueError('Full token mismatch')
        if len(read(folder / 'lifecycle.json')) != 5:
            raise ValueError('Incomplete lifecycle')
        return runtime, env, extension
    paths = list((folder / 'raw').glob('*/result.json'))
    if len(paths) != 1:
        raise ValueError('Expected one benchmark result')
    raw = read(paths[0])
    if raw['git_commit'] != read(out / 'identity.json')['head'] or raw['status'] != 'completed' or len(raw['loads']) != 4:
        raise ValueError('Benchmark identity or completion mismatch')
    recording = raw['compile_recording']
    measured = [r for r in recording['calls'] if r['phase'] == 'measured']
    if not recording['available'] or len(measured) != 20 or any(r['new_backend_invocations'] != 0 for r in measured):
        raise ValueError('Compiled tail callback observed during timing or unavailable')
    records = read(folder / 'outputs.json')
    for case, row in zip(cases, raw['loads']):
        if row['load_id'] != case['id'] or len(row['runs']) != 5 or any(not x['exact_match'] or x['same'] != x['total'] or not math.isfinite(x['time_s']) or x['time_s'] <= 0 for x in row['runs']):
            raise ValueError('Incorrect or incomplete benchmark')
        requests = [r for r in records if r['load'] == case['id'] and r['phase'] != 'reference']
        if len(requests) != 8:
            raise ValueError('Incomplete request diagnostics')
        anchor = requests[2]['diagnostics']
        if any(any(r['diagnostics'][k] != anchor[k] for k in ('capture_count', 'kv_pointers')) for r in requests[3:]):
            raise ValueError('Measured Graph recapture or KV change')
    return raw

def review(out):
    if read(out / 'policy.json') != POLICY:
        raise ValueError('Policy differs')
    processes = read(out / 'processes.json')
    if [p['stage'] for p in processes] != ['tokens-A', 'tokens-B', *ORDER] or any(p['exit_code'] for p in processes):
        raise ValueError('Incomplete stages')
    cases = read(out / 'cases.json')['loads']
    ref = validate_stage(out, 'tokens-A', cases)
    validate_stage(out, 'tokens-B', cases, ref)
    a, b = (read(out / n / 'lifecycle.json') for n in ('tokens-A', 'tokens-B'))
    if any(x['outputs'] != y['outputs'] for x, y in zip(a, b)):
        raise ValueError('Lifecycle differs')
    times = {c['id']: {} for c in cases}
    for stage in ORDER:
        raw = validate_stage(out, stage, cases, ref)
        for case, row in zip(cases, raw['loads']):
            times[case['id']][stage] = [r['time_s'] for r in row['runs']]
    rows = []
    for load, v in times.items():
        a, b = v['A1'] + v['A2'], v['B1'] + v['B2']
        reduction = 100 * (1 - statistics.median(b) / statistics.median(a))
        pairs = [statistics.median(v['B'+i]) < statistics.median(v['A'+i]) for i in ('1', '2')]
        separated = max(b) < min(a)
        rows.append({'load': load, 'reduction_percent': reduction, 'paired': pairs, 'separated': separated,
                     'raw_seconds': v, 'passed': reduction >= 1 and all(pairs) and separated})
    return {'decision': 'MERGE_ACCEPT' if all(r['passed'] for r in rows) else 'NO_GAIN',
            'loads': rows, 'scope': 'one four-load ABBA; not official contest score'}

def main(out):
    out.mkdir(parents=True, exist_ok=True)
    identity = {'head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
                'status': git('status', '--porcelain'),
                'tracked_changes': git('status', '--porcelain', '--untracked-files=no'),
                'untracked_execution_files': untracked_execution_files()}
    write(out / 'identity.json', identity)
    if identity['branch'] != 'exp/joined-inductor-dataflow-tail' or identity['tracked_changes'] or identity['untracked_execution_files']:
        raise ValueError('Require clean experiment branch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, 'HEAD'], cwd=ROOT, check=True)
    source_paths = ['joined_inductor_dataflow_tail/solution.py', 'joined_gemm_inductor/solution.py',
                    'graph_dataflow_compiled_tail/solution.py', 'graph_dataflow_fusion/solution.py',
                    'graph_dataflow_fusion/kernel.py', 'compiled_decode_tail/probe.py',
                    'cross_module_gemm/solution.py', 'cross_module_gemm/core.py',
                    'full_step_graph/solution.py', 'tools/bench_joined_gemm_inductor.py']
    write(out / 'source-sha256.json', {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths})
    write(out / 'policy.json', POLICY)
    (out / 'cases.json').write_bytes((ROOT / 'public_test_data/public_cases.json').read_bytes())
    cases = read(out / 'cases.json')['loads']
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    records = []
    ref = None
    for stage in ('tokens-A', 'tokens-B', *ORDER):
        if git('rev-parse', 'HEAD') != identity['head'] or git('status', '--porcelain', '--untracked-files=no') or untracked_execution_files():
            raise ValueError('Tracked or execution-relevant untracked files changed during session')
        side = 'A' if stage in ('tokens-A', 'A1', 'A2') else 'B'
        cmd = [sys.executable, '-u', str(ROOT / 'joined_inductor_dataflow_tail/worker.py'),
               '--out', str(out / stage), '--entry', side, '--mode', 'tokens' if stage.startswith('tokens-') else 'bench']
        print('START', stage, flush=True)
        with (out / (stage + '.log')).open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        records.append({'stage': stage, 'exit_code': result.returncode, 'command': cmd})
        write(out / 'processes.json', records)
        print('FINISH', stage, result.returncode, flush=True)
        if result.returncode:
            raise ValueError('Worker failed; no retry: ' + stage)
        value = validate_stage(out, stage, cases, ref)
        if ref is None:
            ref = value
    report = review(out)
    write(out / 'report.json', report)
    print('DECISION', report['decision'], flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--review', action='store_true')
    args = p.parse_args()
    if args.review:
        print(json.dumps(review(args.out.resolve()), indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        try:
            main(args.out.resolve())
        except Exception as exc:
            write(args.out / 'report.json', {'decision': 'BLOCKED', 'error': str(exc), 'traceback': traceback.format_exc()})
            traceback.print_exc()
            sys.exit(1)
