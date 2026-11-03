"""One independent, frozen four-load ABBA; reuse the passing token gate."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from long_kv_attention.run_screen import read, write, git, stage_check

POLICY = {'order': ['A1', 'B1', 'B2', 'A2'], 'warmup': 3, 'repeat': 5,
          'decision': 'load 3 reduction >=5%; load 1/2/4 regressions <1%; sum of means decreases; all correctness gates pass',
          'mirrored_and_sample_separation': 'diagnostic only', 'automatic_retry': False,
          'formal_abba_sessions': 1, 'automatic_merge': False}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    prereq = read(ROOT/'long_kv_attention/formal_prerequisite.json')
    if prereq['screen_decision'] != 'POSITIVE_CANDIDATE':
        raise ValueError('Missing positive frozen screen')
    head = git('rev-parse', 'HEAD')
    if git('branch', '--show-current') != 'exp/long-kv-attention' or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Wrong branch or tracked changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', prereq['screen_execution_sha'], head], cwd=ROOT, check=True)
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in prereq['source_sha256']}
    if hashes != prereq['source_sha256']:
        raise ValueError('Computation sources differ from the token-validated screen')
    def sha(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
        return h.hexdigest()
    model = ROOT/'progen2/checkpoints/progen2-medium'
    for name, expected in prereq['runtime']['assets'].items():
        if sha(model/name) != expected:
            raise ValueError('Model asset differs from the accepted token screen: '+name)
    if sha(ROOT/'progen2/tokenizer.json') != prereq['runtime']['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the accepted token screen')
    if sha(ROOT/'public_test_data/public_cases.json') != prereq['cases_sha256']:
        raise ValueError('Public cases differ from the accepted token screen')
    write(out/'identity.json', {'head': head, 'screen_execution_sha': prereq['screen_execution_sha'],
                                'base': prereq['base'], 'source_sha256': hashes,
                                'token_lifecycle_evidence': prereq['screen_archive_sha256']})
    write(out/'prerequisite.json', prereq)
    write(out/'policy.json', POLICY)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(out/'cases.json')['loads']
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101',
               LONG_KV_FORMAL_PREREQUISITE=str(ROOT/'long_kv_attention/formal_prerequisite.json'))
    processes, results = [], {}
    for stage in POLICY['order']:
        if git('rev-parse', 'HEAD') != head or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Tracked checkout changed during ABBA')
        entry = 'control' if stage[0] == 'A' else 'candidate'
        cmd = [sys.executable, '-u', str(ROOT/'long_kv_attention/worker.py'),
               '--out', str(out/stage), '--entry', entry, '--mode', 'bench']
        print('START', stage, flush=True)
        with (out/(stage+'.log')).open('w', encoding='utf-8') as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append({'stage': stage, 'exit_code': proc.returncode})
        write(out/'processes.json', processes)
        print('FINISH', stage, proc.returncode, flush=True)
        if proc.returncode:
            failure = out/stage/'failure.json'
            raise ValueError((read(failure)['error'] if failure.exists() else 'worker failed') + ': ' + stage)
        results[stage] = stage_check(out/stage, 'bench', entry, cases)
        runtime = read(out/stage/'runtime.json')
        environment = read(out/stage/'environment-before.json')
        extension = read(out/stage/'native-extension.json')
        if any(runtime[k] != v for k, v in prereq['runtime'].items()):
            raise ValueError('Runtime differs from the accepted token screen')
        if any(environment[k] != v for k, v in prereq['environment'].items()):
            raise ValueError('Environment differs from the accepted token screen')
        if extension['sha256'] != prereq['native_extension']['sha256']:
            raise ValueError('JIT binary differs from token-screen binary; inspect or revalidate before reuse')
    rows = []
    for i, case in enumerate(cases):
        samples = {s: [r['time_s'] for r in results[s]['loads'][i]['runs']] for s in POLICY['order']}
        a, b = samples['A1']+samples['A2'], samples['B1']+samples['B2']
        ma, mb = statistics.mean(a), statistics.mean(b)
        rows.append({'load': case['id'], 'control_mean_s': ma, 'candidate_mean_s': mb,
                     'reduction_pct': 100*(1-mb/ma), 'samples_s': samples,
                     'mirror_differences_s': [statistics.mean(samples['B1'])-statistics.mean(samples['A1']),
                                              statistics.mean(samples['B2'])-statistics.mean(samples['A2'])],
                     'all_candidate_samples_faster': max(b) < min(a)})
    a = sum(x['control_mean_s'] for x in rows)
    b = sum(x['candidate_mean_s'] for x in rows)
    passed = rows[2]['reduction_pct'] >= 5 and all(rows[i]['reduction_pct'] > -1 for i in (0,1,3)) and b < a
    report = {'decision': 'FORMAL_ABBA_PASS' if passed else 'NO_GAIN', 'loads': rows,
              'control_total_s': a, 'candidate_total_s': b, 'total_reduction_pct': 100*(1-b/a),
              'policy': POLICY, 'integration': 'NOT_AUTHORIZED'}
    write(out/'report.json', report)
    print('DECISION', report['decision'], flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: run_formal.py OUTPUT_DIRECTORY')
    output = Path(sys.argv[1]).resolve()
    if output.exists():
        raise SystemExit('Output directory already exists')
    try:
        run(output)
    except Exception as exc:
        if output.exists():
            write(output/'failure.json', {'decision': 'BLOCKED', 'error': str(exc), 'traceback': traceback.format_exc()})
        traceback.print_exc()
        sys.exit(1)
