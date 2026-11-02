"""Outer execution checks only. No change to the frozen experiment policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
PERSISTENT = Path('/public/home/xdzs2026_b0651')
# Raw bit JSON, compiler evidence, both cumulative archives and headroom.
# This is an execution storage reservation, not a performance threshold.
MIN_FREE = 10 * 1024**3


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def storage(parent):
    p = Path(parent)
    if not p.is_absolute():
        raise ValueError('PARENT must be absolute')
    p = p.resolve()
    if not p.is_relative_to(PERSISTENT.resolve()):
        raise ValueError('Resolved PARENT outside persistent home: ' + str(p))
    # Do not mkdir into an unexpected filesystem. Inspect the closest ancestor.
    existing = p
    while not existing.exists():
        existing = existing.parent
    def mount_at(path):
        raw = subprocess.check_output(['findmnt', '--json', '--target', str(path),
                                       '--output', 'TARGET,SOURCE,FSTYPE,OPTIONS'], text=True)
        rows = json.loads(raw)['filesystems']
        if len(rows) != 1 or rows[0]['fstype'] not in ('nfs', 'nfs4'):
            raise ValueError('Expected nfs/nfs4 mount; actual: ' + raw.strip())
        return rows[0]
    mount_at(existing)
    p.mkdir(parents=True, exist_ok=True)
    p = p.resolve(strict=True)
    if not p.is_relative_to(PERSISTENT.resolve()):
        raise ValueError('PARENT resolved outside persistent home after mkdir')
    mount = mount_at(p)
    if not os.access(p, os.W_OK | os.X_OK):
        raise ValueError('Persistent directory is not writable: ' + str(p))
    free = shutil.disk_usage(p).free
    if free < MIN_FREE:
        raise ValueError('Insufficient NFS space: free=%d required=%d' % (free, MIN_FREE))
    return dict(parent=str(p), mount=mount, free_bytes=free, minimum_free_bytes=MIN_FREE)


def git_identity(root, expected):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args])
    record = dict(head=git('rev-parse', 'HEAD').decode().strip(),
                  branch=git('branch', '--show-current').decode().strip(),
                  status=git('status', '--porcelain=v1', '--untracked-files=all').decode(),
                  import_environment={k: os.environ.get(k) for k in
                      ('PATH', 'PYTHONPATH', 'PYTHONHOME', 'BASH_ENV', 'VIRTUAL_ENV')},
                  python_executable=sys.executable, isolated_sys_path=sys.path)
    tracked = [p for p in git('diff', '--name-only', '-z').decode().split('\0') if p]
    staged = [p for p in git('diff', '--cached', '--name-only', '-z').decode().split('\0') if p]
    untracked = [p for p in git('ls-files', '--others', '--exclude-standard', '-z').decode().split('\0') if p]
    # Root data tarballs cannot be imported and are never selected as input.
    unsafe = [p for p in untracked if '/' in p or not p.endswith('.tar.gz') or not (root/p).is_file() or (root/p).is_symlink()]
    ignored = [p for p in git('ls-files', '--others', '--ignored', '--exclude-standard', '-z').decode().split('\0') if p]
    # Existing package caches/build products are already covered by runtime/library
    # evidence. Block ignored Python source or direct import shadows in source trees.
    cache_roots = ('.cache/', '.venv/', 'venv/', 'env/', 'results/', 'out/', '_incoming/')
    shadows = [p for p in ignored if not p.startswith(cache_roots) and
               (p.endswith(('.py', '.pth', '.so')) or (p.endswith('.pyc') and '__pycache__/' not in p))]
    record.update(untracked=untracked, unsafe_untracked=unsafe, ignored_import_shadows=shadows,
                  ignored_runtime_roots=list(cache_roots), tracked_changes=tracked, staged_changes=staged)
    errors = []
    if record['head'] != expected: errors.append('HEAD mismatch')
    if record['branch'] != 'feat/graph-ablation-revival': errors.append('Branch mismatch')
    if tracked or staged: errors.append('Tracked or staged changes')
    if unsafe or shadows: errors.append('Unreviewed untracked/importable files')
    if any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'BASH_ENV')):
        errors.append('Unreviewed Python/Shell import environment')
    record['errors'] = errors
    if not errors:
        names = git('ls-files', '-z').decode().split('\0')
        record['actual_source_sha256'] = {p: digest(root/p) for p in names if p and
            not p.startswith(('docs/', 'reports/')) and (root/p).is_file()}
        record['orchestration_sha256'] = {p.name: digest(p) for p in Path(__file__).parent.glob('*')
                                         if p.name in ('execution_checks.py', 'run_two_abba.sh')}
    return record


def device(out):
    sys.path[:0] = [str(ROOT/'tools'), str(ROOT)]
    from graph_ablation_common import identity, CONFIG
    from run_graph_ablation import preflight
    before = identity()
    (out/'identity.json').write_text(json.dumps(before, indent=2)+'\n')
    (out/'policy.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
    preflight(before)
    assets = {
        'progen2/checkpoints/progen2-medium/pytorch_model.bin': '545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2',
        'progen2/checkpoints/progen2-medium/config.json': '47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8',
        'progen2/tokenizer.json': 'e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc'}
    actual = {p: digest(ROOT/p) for p in assets}
    (out/'asset-sha256.json').write_text(json.dumps(actual, indent=2)+'\n')
    if actual != assets: raise ValueError('Public asset hash mismatch')
    import public_test
    public_test.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    e = environment(torch)
    (out/'environment.json').write_text(json.dumps(e, indent=2)+'\n')
    require_runtime(torch, e)
    if (str(torch.__version__).split('+')[0] != '2.4.1' or str(torch.version.hip) != '6.1.25065'
            or not str(e['arch']).startswith('gfx936')):
        raise ValueError('Runtime differs from audited Torch/HIP/DCU environment')


def complete(run, variant):
    r = json.loads(Path(str(run)+'.offline-review.json').read_text())
    if r['phase'] != 'abba' or r['variants'][variant]['status'] != 'COMPLETED':
        raise ValueError('Not a complete ABBA')
    if set(r['variants'][variant]['loads']) != {'load1_b1_l32_g256', 'load2_b8_l32_g256'}:
        raise ValueError('Required loads missing')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('storage', 'git', 'device', 'complete'))
    p.add_argument('value')
    p.add_argument('extra', nargs='?')
    args = p.parse_args()
    if args.mode == 'storage': print(json.dumps(storage(args.value)))
    elif args.mode == 'git':
        if Path.cwd().resolve() != ROOT: raise ValueError('Run from the reviewed repository root')
        record = git_identity(ROOT, args.value)
        Path(args.extra).write_text(json.dumps(record, indent=2)+'\n')
        if record['errors']: raise ValueError('; '.join(record['errors']))
    elif args.mode == 'device': device(Path(args.value))
    else: complete(Path(args.value), args.extra)
