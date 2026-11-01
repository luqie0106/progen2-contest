"""Run bounded Default evidence capture, preserving failures and provenance."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = '6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56'


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--output-root', required=True)
    p.add_argument('--submission', choices=['qk_joint_rope', 'qkv_fp32_optimized'], default='qk_joint_rope')
    p.add_argument('--seconds-per-stage', type=int, default=300)
    a = p.parse_args()
    if not 30 <= a.seconds_per_stage <= 900:
        p.error('seconds-per-stage must be 30..900')
    if git('branch', '--show-current') != 'feat/attention-out-proj-fp32':
        p.error('Use independent feature branch, not detached HEAD/integration/main')
    if git('status', '--porcelain'):
        p.error('Tracked/untracked worktree changes found; preserve them and use a clean worktree')
    if git('merge-base', 'HEAD', BASE) != BASE:
        p.error('Feature does not descend from reviewed integration base')
    if git('rev-parse', 'origin/integration/fp32-optimized') != BASE:
        p.error('Integration tracking ref differs from reviewed base; review drift before running')
    for key in ('PYTORCH_TUNABLEOP_ENABLED', 'PYTORCH_TUNABLEOP_TUNING', 'ROCBLAS_LAYER'):
        if os.environ.get(key, '0').lower() not in ('', '0', 'false'):
            p.error(f'{key} is active; identify Default configuration before timing')
    model, tokenizer = Path(a.model_dir).resolve(), Path(a.tokenizer).resolve()
    if not model.is_dir() or not tokenizer.is_file():
        p.error('Model directory/tokenizer missing')
    run = Path(a.output_root).resolve() / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run.mkdir(parents=True, exist_ok=False)
    print(f'Output: {run}', flush=True)
    manifest = dict(commit=git('rev-parse', 'HEAD'), reviewed_base=BASE,
                    remote_tracking_base=git('rev-parse', 'origin/integration/fp32-optimized'),
                    submission=a.submission, stages=[], status='running')
    def save():
        (run / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save()
    try:
        hashes = {}
        for path in [tokenizer] + sorted(x for x in model.rglob('*') if x.is_file()):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            hashes[str(path)] = h.hexdigest()
        (run / 'assets_sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
        for mode in ('timing', 'trace'):
            command = [sys.executable, str(ROOT / 'attention_out_proj_fp32/probe.py'),
                       '--model-dir', str(model), '--tokenizer', str(tokenizer),
                       '--submission', a.submission, '--mode', mode,
                       '--repeat', '12', '--output', str(run / mode)]
            env = dict(os.environ)
            if mode == 'trace':
                env.update(ROCBLAS_LAYER='1', ROCBLAS_LOG_TRACE_PATH=str(run / 'rocblas.trace'))
            row = dict(mode=mode, command=command, timeout_seconds=a.seconds_per_stage)
            manifest['stages'].append(row)
            save()
            start = time.monotonic()
            with (run / f'{mode}.log').open('w', encoding='utf-8') as log:
                try:
                    completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, timeout=a.seconds_per_stage)
                    row['returncode'] = completed.returncode
                except subprocess.TimeoutExpired:
                    row['timeout'] = True
                    raise RuntimeError(f'{mode} exceeded budget; stopped without retry')
                finally:
                    row['elapsed_seconds'] = time.monotonic() - start
                    save()
            if completed.returncode:
                raise RuntimeError(f'{mode} failed; inspect {mode}.log; no next stage')
        manifest['status'] = 'captured_default_only'
    except BaseException as exc:
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
