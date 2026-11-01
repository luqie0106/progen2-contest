#!/usr/bin/env python3
"""Collect original baseline vs pinned FP32 integration ABBA and B1/B8 traces."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PIN = '11e27f85bf3e64202c0e3772bf19571eae762a28'
BRANCH = 'integration/fp32-optimized'
EXTRAS = {'tools/fp32_current_worker.py', 'tools/run_fp32_current_state.py',
          'tools/summarize_fp32_current_state.py', 'reports/', 'reports/fp32_integration_current_state.md'}


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).rstrip('\n')


def hashes(paths):
    result = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
                h.update(chunk)
        result[str(path.relative_to(ROOT))] = h.hexdigest()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=ROOT / 'data/fp32-current')
    args = p.parse_args()
    os.chdir(ROOT)
    if git('branch', '--show-current') != BRANCH or git('rev-parse', 'HEAD') != PIN:
        raise ValueError('Requires integration/fp32-optimized at exactly ' + PIN)
    from qkv_combination_status import validate_workspace_status
    status = git('status', '--short')
    validate_workspace_status('\n'.join(line for line in status.splitlines()
                            if not (line.startswith('?? ') and line[3:] in EXTRAS)))
    args.output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='session-', dir=args.output_root.resolve()))
    print('EXACT_RUN=' + str(run), flush=True)
    print('Hashing model and source files outside measurement; this may take several minutes', flush=True)
    env = dict(os.environ, PROGEN_ATTENTION_BACKEND='sdpa-math', PROGEN_QKV_LAYOUT='native',
               PROGEN_MLP_VARIANT='custom-gelu', PROGEN_MLP_DTYPE='float32', PROGEN_QKV_GROUPED='1')
    sources = [ROOT / x for x in git('ls-files', '-z').split('\0') if x and (ROOT / x).is_file()]
    sources += [ROOT / x for x in sorted(EXTRAS) if (ROOT / x).is_file() and ROOT / x not in sources]
    weights = ROOT / 'progen2/checkpoints/progen2-medium'
    assets = [ROOT / 'progen2/tokenizer.json'] + sorted(x for x in weights.rglob('*') if x.is_file())
    if len(assets) < 2:
        raise ValueError('Model assets missing')
    manifest = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(), git_branch=BRANCH, git_commit=PIN, git_status_short=status,
                    source_sha256=hashes(sources), model_sha256=hashes(assets), processes=[],
                    environment=env, argv=sys.argv)
    # Save relevant environment, never credentials from the complete process environment.
    manifest['environment'] = {k:v for k,v in env.items() if k.startswith(
        ('PROGEN_', 'HIP_', 'ROCR_', 'CUDA_', 'OMP_', 'MKL_', 'HSA_', 'PYTORCH_'))}

    def save():
        (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    def execute(name, cmd):
        if git('branch', '--show-current') != BRANCH or git('rev-parse', 'HEAD') != PIN or git('status', '--short') != status or hashes(sources) != manifest['source_sha256']:
            raise ValueError('Source/workspace changed')
        row = dict(name=name, argv=cmd, command=shlex.join(cmd),
                   started_utc=datetime.now(timezone.utc).isoformat(),
                   git_branch=git('branch', '--show-current'), git_commit=git('rev-parse', 'HEAD'),
                   git_status_short=git('status', '--short'), output_dir=str(run / name))
        manifest['processes'].append(row)
        save()
        print('BEGIN ' + name + ': ' + row['command'], flush=True)
        with (run / (name + '.log')).open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end='', flush=True)
                code = proc.wait()
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
        row.update(exit_code=code, finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        if code:
            raise RuntimeError(name + ' failed; no further acquisition')

    save()
    try:
        execute('pip-freeze', [sys.executable, '-m', 'pip', 'freeze'])
        for name, entry in [('A1','baseline'), ('B1','qkv_fp32_optimized'),
                            ('B2','qkv_fp32_optimized'), ('A2','baseline')]:
            execute('processes-' + name, ['ps', '-eo', 'pid,ppid,stat,etime,args'])
            execute(name, [sys.executable, '-u', 'tools/fp32_current_worker.py', '--mode', 'bench',
                           '--entry', entry, '--out', str(run / name)])
        for label, load in [('profile-B1','load1_b1_l32_g256'), ('profile-B8','load2_b8_l32_g256')]:
            execute(label, [sys.executable, '-u', 'tools/fp32_current_worker.py', '--mode', 'profile',
                            '--entry', 'qkv_fp32_optimized', '--load', load, '--out', str(run / label)])
            dirs = list((run / label / 'raw').iterdir())
            if len(dirs) != 1:
                raise ValueError('Expected exactly one raw profile directory')
            execute(label + '-accounting', [sys.executable, 'tools/check_profile_accounting.py', str(dirs[0])])
        if hashes(sources) != manifest['source_sha256'] or git('status', '--short') != status or git('rev-parse', 'HEAD') != PIN:
            raise ValueError('Source/workspace changed during acquisition')
        manifest['status'] = 'completed'
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                        git_commit_after=git('rev-parse', 'HEAD'), git_status_after=git('status', '--short'))
        save()
    execute('summary', [sys.executable, 'tools/summarize_fp32_current_state.py', str(run)])
    print('COMPLETE_RUN=' + str(run), flush=True)


if __name__ == '__main__':
    main()
