#!/usr/bin/env python3
"""Run one manual experiment stage; keep verbose stderr in a separate file."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_stage(root, name, command):
    root.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = root / f'{name}.log', root / f'{name}.stderr.log'
    ledger = root / 'stages.jsonl'
    def append(row):
        with ledger.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    started = time.perf_counter()
    context = dict(stage=name, command=command, cwd=str(Path.cwd()),
                   stdout_file=stdout_path.name, stderr_file=stderr_path.name,
                   environment={key: os.getenv(key) for key in (
                       'PROGEN_COMPILE_SCOPE', 'PROGEN_COMPILE_MODE', 'PROGEN_COMPILE_DYNAMIC',
                       'PROGEN_COMPILE_REPORT', 'TORCH_LOGS', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR')})
    append(dict(context, event='start', at_utc=utc()))
    print(f'[{name}] BEGIN; detailed diagnostics: {stderr_path}', flush=True)
    child = None
    code = 1
    try:
        with stdout_path.open('w') as stdout, stderr_path.open('w') as stderr:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr,
                                     text=True, errors='replace', bufsize=1)
            with child.stdout:
                for line in child.stdout:
                    stdout.write(line)
                    stdout.flush()
                    print(line, end='', flush=True)
            code = child.wait()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        with stderr_path.open('a') as f:
            f.write(f'\nStage launcher: {type(exc).__name__}: {exc}\n')
        raise
    finally:
        append(dict(context, event='end', at_utc=utc(), returncode=code,
                    status='completed' if code == 0 else 'failed',
                    elapsed_s=time.perf_counter() - started))
        print(f'[{name}] {"COMPLETED" if code == 0 else "FAILED"} (exit={code})', flush=True)
        if code != 0 and stderr_path.exists():
            print(f'Last diagnostic lines from {stderr_path}:', file=sys.stderr)
            with stderr_path.open(errors='replace') as stream:
                print(''.join(deque(stream, maxlen=40)), file=sys.stderr)
    return code if code >= 0 else 128 - code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--stage', required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not re.fullmatch(r'[A-Za-z0-9_.-]+', args.stage):
        p.error('Provide a valid stage name and command after --')
    raise SystemExit(run_stage(args.run_root.resolve(), args.stage, command))


if __name__ == '__main__':
    main()
