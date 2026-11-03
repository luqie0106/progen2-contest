"""Run full public token gate, then one four-load paired screen, no retries."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ['TAIL_RUN'])
sys.path.insert(0, str(ROOT / 'tools'))
from run_storage import set_run_permissions


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = {'head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
              'tracked_changes': git('status', '--porcelain', '--untracked-files=no')}
    write('identity.json', before)
    if before['branch'] not in ('feat/compiled-decode-tail', 'exp/compiled-tail-premerge') or before['tracked_changes']:
        raise ValueError('Expected clean tracked experiment branch')
    source_paths = ['compiled_decode_tail/solution.py', 'compiled_decode_tail/probe.py', 'compiled_decode_tail/compat.py',
                    'compiled_decode_tail/worker.py', 'compiled_decode_tail/screen.py',
                    'cross_module_gemm/core.py', 'cross_module_gemm/solution.py',
                    'full_step_graph/solution.py', 'tools/full_step_graph_worker.py']
    write('source-sha256.json', {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths})
    (OUT/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    stages = [('tokens-A','A','tokens'), ('tokens-C','C','tokens'),
              ('screen-A','A','bench'), ('screen-C','C','bench')]
    records = []
    for name, side, mode in stages:
        if git('rev-parse', 'HEAD') != before['head'] or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Source changed during session')
        command = [sys.executable, '-u', str(ROOT/'compiled_decode_tail/worker.py'),
                   '--out', str(OUT/name), '--side', side, '--mode', mode]
        print('START', name, flush=True)
        with (OUT/(name+'.log')).open('w') as log:
            done = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        records.append({'stage': name, 'exit_code': done.returncode, 'command': command})
        write('processes.json', records)
        print('FINISH', name, done.returncode, flush=True)
        if done.returncode:
            raise ValueError('Worker failed; no retry: '+name)
        runtimes = [json.loads((OUT/n/'runtime.json').read_text()) for n, _, _ in stages[:len(records)]]
        native = [r['native'] for r in runtimes]
        if any(n != native[0] for n in native):
            raise ValueError('Loaded native library identity differs between workers')
        names = [n for n, _, _ in stages[:len(records)]]
        extensions = [json.loads((OUT/n/'native-extension.json').read_text()) for n in names]
        if any(n['sha256'] != extensions[0]['sha256'] for n in extensions):
            raise ValueError('Loaded native extension identity differs between workers')
        environments = [json.loads((OUT/n/'environment-before.json').read_text()) for n in names]
        for e in environments[1:]:
            for key in ('torch', 'hip', 'arch', 'precision', 'tunable', 'env'):
                if e[key] != environments[0][key]:
                    raise ValueError('Runtime environment differs: '+key)
        if not json.loads((OUT/name/'observed-progression.json').read_text()):
            raise ValueError('Missing observed Graph progression: '+name)
    cases = json.loads((OUT/'cases.json').read_text())['loads']
    times = {}
    for name, _, _ in stages[2:]:
        paths = list((OUT/name/'raw').glob('*/result.json'))
        if len(paths) != 1:
            raise ValueError('Expected exactly one benchmark result for '+name)
        raw = json.loads(paths[0].read_text())
        if raw['status'] != 'completed' or len(raw['loads']) != 4:
            raise ValueError('Incomplete benchmark: '+name)
        for case, load in zip(cases, raw['loads']):
            if case['id'] != load['load_id'] or len(load['runs']) != 5 or any(not r['exact_match'] for r in load['runs']):
                raise ValueError('Incomplete or mismatched benchmark tokens')
            times.setdefault(case['id'], {})[name[-1]] = [r['time_s'] for r in load['runs']]
        if name == 'screen-C':
            observed = json.loads((OUT/name/'outputs.json').read_text())
            for case in cases:
                requests = [r for r in observed if r['load'] == case['id'] and r['phase'] != 'reference']
                if len(requests) != 8:
                    raise ValueError('Missing Graph warmup or measured requests')
                anchor = requests[2]['diagnostics']
                for request in requests[3:]:
                    if any(request['diagnostics'][key] != anchor[key] for key in ('capture_count', 'kv_pointers')):
                        raise ValueError('Candidate Graph recaptured or KV reallocated during measurement')
    rows = []
    for load, samples in times.items():
        a, c = statistics.mean(samples['A']), statistics.mean(samples['C'])
        rows.append({'load': load, 'raw_seconds': samples, 'control_mean_s': a,
                     'candidate_mean_s': c, 'reduction_pct': 100*(1-c/a)})
    passed = max(r['reduction_pct'] for r in rows) >= 2 and min(r['reduction_pct'] for r in rows) > -1
    write('report.json', {'decision': 'GO_FOR_ABBA' if passed else 'NO_GAIN', 'loads': rows,
                          'rule': 'at least one >=2% reduction and no regression >=1%; all tokens and Graph checks pass',
                          'official_score': 'not measured', 'merge': 'not done'})
    print('SCREEN', 'GO_FOR_ABBA' if passed else 'NO_GAIN', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write('report.json', {'decision': 'BLOCKED', 'error': str(exc), 'traceback': traceback.format_exc()})
        traceback.print_exc()
        sys.exit(1)
