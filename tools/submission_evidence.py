#!/usr/bin/env python3
"""Run the unchanged official test once per arm and save final submission evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import traceback

from run_storage import create_run_dir, set_run_permissions

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path('/public/home/xdzs2026_b0651/results')
HARNESS = ('run_public_test.sh', 'public_test.py', 'check_environment.py',
           'public_test_data/public_cases.json', 'tools/submission_evidence.py',
           'tools/run_storage.py')


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def hashes(run):
    paths = [p for folder in ('submission', 'baseline', 'harness')
             for p in (run / folder).rglob('*')
             if p.is_file() and not p.is_symlink()
             and 'evidence' not in p.relative_to(run).parts
             and '__pycache__' not in p.parts and p.suffix != '.pyc']
    return {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def check(run):
    """Offline verification of this run only; require the accepted 100% token gate."""
    identity = json.loads((run / 'identity.json').read_text())
    # Check saved sources only; runtime caches are not part of the submission.
    for name, expected in identity['source_sha256'].items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == expected, name
    cases = json.loads((run / 'harness/public_test_data/public_cases.json').read_text())['loads']
    records = {}
    for arm in ('baseline', 'submission'):
        evidence = run / 'submission/evidence'
        assert (run / f'{arm}-exit-code.txt').read_text().strip() == '0', arm
        assert (evidence / f'{arm}.log').stat().st_size > 0, arm
        data = json.loads((evidence / f'{arm}_public.json').read_text())
        assert data['purpose'] == 'contest_test_record', arm
        assert Path(data['submission']) == Path(identity['run_dir']) / arm, arm
        assert len(data['loads']) == len(cases) == 4, arm
        assert data['all_public_references_exact'] is True, arm
        for row, case in zip(data['loads'], cases):
            assert row['load_id'] == case['id'], row
            for key in ('batch_size', 'prefix_tokens', 'new_tokens'):
                assert row[key] == case[key], row
            assert row['same'] == row['total'] == case['batch_size'] * case['new_tokens'], row
            assert row['consistency_rate'] == 1 and row['exact_match'] is True, row
            assert math.isfinite(row['time_s']) and row['time_s'] > 0, row
        records[arm] = data
    for key in ('device', 'torch', 'hip'):
        assert records['baseline'][key] == records['submission'][key], key
    summary = []
    for a, b in zip(records['baseline']['loads'], records['submission']['loads']):
        summary.append(dict(load_id=a['load_id'], baseline_s=a['time_s'],
                            submission_s=b['time_s'], speedup=a['time_s'] / b['time_s'],
                            same=b['same'], total=b['total']))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('EVIDENCE_CHECK_PASSED (four loads, both arms 100%)', flush=True)
    return summary


def run_test(run, arm):
    evidence = run / 'submission/evidence'
    command = ['bash', str(run / 'harness/run_public_test.sh'), str(run / arm)]
    env = dict(os.environ, RESULT_FILE=str(evidence / f'{arm}_public.json'),
               PYTHONUNBUFFERED='1')
    with (evidence / f'{arm}.log').open('w') as log:
        header = f"RESULT_FILE={env['RESULT_FILE']} {shlex.join(command)}\n"
        print(header, end='', flush=True)
        log.write(header)
        with subprocess.Popen(command, cwd=run / 'harness', env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
    (run / f'{arm}-exit-code.txt').write_text(f'{code}\n')
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, help='Offline check of an explicit run directory')
    parser.add_argument('--repo', type=Path, default=ROOT, help='Repository and shared assets directory')
    parser.add_argument('--ref', default='origin/main', help='Committed source to export (default: origin/main)')
    args = parser.parse_args()
    ROOT = args.repo.resolve()
    if args.check:
        check(args.check.resolve())
        return 0
    run = create_run_dir(RESULTS, ROOT).resolve()
    print(f'EVIDENCE_RUN {run}', flush=True)
    code = 1
    try:
        sha = git('rev-parse', args.ref)
        archive = subprocess.check_output(['git', '-C', str(ROOT), 'archive', sha,
                                           'submission', 'baseline', *HARNESS])
        subprocess.run(['tar', '-xf', '-', '-C', str(run)], input=archive, check=True)
        harness = run / 'harness'
        harness.mkdir()
        for name in HARNESS:
            target = harness / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (run / name).rename(target)
        (harness / 'progen2').symlink_to(ROOT / 'progen2', target_is_directory=True)
        (harness / '.cache').symlink_to(ROOT / '.cache', target_is_directory=True)
        evidence = run / 'submission/evidence'
        evidence.mkdir()
        identity = dict(run_dir=str(run), git_commit=sha, source_ref=args.ref,
                        git_branch=git('branch', '--show-current'),
                        git_status=git('status', '--short', '--branch'),
                        source_sha256=hashes(run))
        write_json(run / 'identity.json', identity)
        for arm in ('baseline', 'submission'):
            run_test(run, arm)
        write_json(run / 'check.json', check(run))
        code = 0
    except KeyboardInterrupt:
        code = 130
        (run / 'error.log').write_text(traceback.format_exc())
    except Exception:
        error = traceback.format_exc()
        (run / 'error.log').write_text(error)
        print(error, flush=True)
    finally:
        (run / 'exit-code.txt').write_text(f'{code}\n')
        set_run_permissions(run)
        bundle = run.with_suffix('.tar')
        with tarfile.open(bundle, 'w') as tar:
            # Shared model/cache links are runtime resources, not evidence.
            tar.add(run, arcname=run.name,
                    filter=lambda member: None if member.issym() else member)
        bundle.chmod(0o777)
        print(f'SUBMISSION_DIR {run / "submission"}', flush=True)
        print(f'EVIDENCE_TAR {bundle}', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
