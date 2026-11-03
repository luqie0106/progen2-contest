"""Verify the merged submission entry on the four public requests once."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from long_kv_attention.run_screen import read, write, git, stage_check


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    prereq = read(ROOT/'long_kv_attention/formal_prerequisite.json')
    head = git('rev-parse', 'HEAD')
    if git('branch', '--show-current') not in ('exp/long-kv-integration-smoke', 'integration/fp32-optimized') or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Expected the integration smoke or integration branch and no tracked changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', '78cc9b78b03700d7d49105b0ec408cbfed9e94e1', head], cwd=ROOT, check=True)
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in prereq['source_sha256']}
    if hashes != prereq['source_sha256']:
        raise ValueError('Merged computation differs from the validated candidate')
    entry = (ROOT/'submission/solution.py').read_text()
    if 'from long_kv_attention.solution import Solution' not in entry:
        raise ValueError('Unexpected submission entry')
    case_bytes = (ROOT/'public_test_data/public_cases.json').read_bytes()
    if hashlib.sha256(case_bytes).hexdigest() != prereq['cases_sha256']:
        raise ValueError('Public cases differ from the validated candidate')
    write(out/'identity.json', {'head': head, 'screen_execution_sha': prereq['screen_execution_sha'],
                                'source_sha256': hashes, 'submission_sha256': hashlib.sha256(entry.encode()).hexdigest()})
    (out/'cases.json').write_bytes(case_bytes)
    cases = json.loads(case_bytes)['loads']
    # The existing lifecycle checker compares against tokens-A. Its A/B/A
    # requests use public prefixes; an 8-token run must match the first eight
    # tokens of that same public full-generation reference.
    long_ref = cases[2]['reference_outputs']
    short_ref = [s[:8] for s in cases[0]['reference_outputs']]
    ref_dir = out/'tokens-A'
    ref_dir.mkdir()
    write(ref_dir/'lifecycle.json', [{'outputs': value} for value in
          (long_ref, short_ref, long_ref, short_ref, long_ref)])
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101',
               LONG_KV_FORMAL_PREREQUISITE=str(ROOT/'long_kv_attention/formal_prerequisite.json'))
    cmd = [sys.executable, '-u', str(ROOT/'long_kv_attention/worker.py'),
           '--out', str(out/'integration'), '--entry', 'integration', '--mode', 'tokens']
    with (out/'integration.log').open('w') as log:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    write(out/'process.json', {'exit_code': proc.returncode})
    if proc.returncode:
        failure = out/'integration/failure.json'
        raise ValueError(read(failure)['error'] if failure.exists() else 'Integration worker failed')
    rows = stage_check(out/'integration', 'tokens', 'candidate', cases)
    runtime = read(out/'integration/runtime.json')
    if any(runtime[k] != value for k, value in prereq['runtime'].items()):
        raise ValueError('Model/native runtime differs from the validated candidate')
    write(out/'report.json', {'decision': 'INTEGRATION_PASS', 'head': head,
                              'entry': 'submission/solution.py -> long_kv_attention/solution.py',
                              'tokens_same': sum(r['comparison']['same'] for r in rows),
                              'tokens_total': sum(r['comparison']['total'] for r in rows),
                              'graph_kv_and_lifecycle': 'PASS', 'route_observation': 'PASS'})
    print('DECISION INTEGRATION_PASS', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: integration_smoke.py OUTPUT_DIRECTORY')
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        raise SystemExit('Output directory already exists')
    try:
        run(out)
    except Exception as exc:
        if out.exists():
            write(out/'failure.json', {'decision': 'INTEGRATION_BLOCKED', 'error': str(exc),
                                       'traceback': traceback.format_exc()})
        traceback.print_exc()
        sys.exit(1)
