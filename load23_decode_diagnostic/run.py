"""Run two independent real-request diagnostic processes and retain evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions
from mlp_native_common import sha, write

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
LOADS = ('load2_b8_l32_g256', 'load3_b4_l32_g512')


ACCEPTED_RUN = '20261103T235507Z-detached-2_6e3lnl'
ACCEPTED_ARCHIVE_SHA = 'a1f740f764182f7acf4ff9d29efd112ee817ac40e1e4a7b531f7eb8b82557426'
CACHE_KEYS = {
    ('8', 'partial'): 'B_a6EZolbrG2E9lLwSqiVRv6Z4Pn1w02mZdu-0yc6MU',
    ('8', 'finish'): 'DRo1HYZV5hD0NgNCvVBjTnaLU5HzOHA-PLkmb5-hkbo',
    ('4', 'partial'): 'fvh37MpU_J1ALYuG3nEekDqeDx3sXoND5IQkL8chTGE',
    ('4', 'finish'): 'rJIeZNqYvx668y6YIvLEXTkOFpFJZqN_TUUEmNYjju8',
}


def seed_accepted_cache(folder, archive_path):
    archive_path = archive_path.resolve(strict=True)
    archive_sha = sha(archive_path)
    if archive_sha != ACCEPTED_ARCHIVE_SHA:
        raise ValueError('Accepted cache archive SHA-256 differs')
    prerequisite = json.loads((ROOT / 'fc_out_full/prerequisite.json').read_text())
    expected = prerequisite['candidate_kernels']
    seeded = []
    with tarfile.open(archive_path, 'r:') as archive:
        for (batch, role), key in CACHE_KEYS.items():
            source = f'{ACCEPTED_RUN}/triton/{key}'
            destination = folder.resolve() / 'triton' / key
            manifest = f'__grp___{role}.json'
            binary = f'_{role}.hsaco'
            group = json.load(archive.extractfile(f'{source}/{manifest}'))
            files = group['child_paths']
            code = archive.extractfile(f'{source}/{binary}').read()
            digest = hashlib.sha256(code).hexdigest()
            if binary not in files or digest != expected[batch][role]:
                raise ValueError(f'Accepted cache binary differs: B{batch} {role}')
            destination.mkdir(parents=True, exist_ok=False)
            for name in files:
                payload = code if name == binary else archive.extractfile(f'{source}/{name}').read()
                (destination / name).write_bytes(payload)
                files[name] = str(destination / name)
            write(destination / manifest, group)
            seeded.append(dict(batch=int(batch), role=role, member=f'{source}/{binary}',
                               path=str(destination / binary), sha256=digest))
    write(folder / 'accepted-cache.json', dict(archive=str(archive_path), sha256=archive_sha, kernels=seeded))


def run(folder, mode, accepted_cache_archive=None):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(folder / 'execution.json', dict(head=head, base=BASE, mode=mode,
                                          native_requested=os.environ.get('PROGEN_MLP_NATIVE_SO')))
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    changed = subprocess.check_output(['git', 'diff', '--name-only', BASE, 'HEAD'], cwd=ROOT, text=True).splitlines()
    allowed = ('load23_decode_diagnostic/', 'load23_attention_tile64/', 'load23_combined_screen/')
    if any(not p.startswith(allowed) for p in changed):
        raise ValueError('Execution tree differs from diagnostic base')
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no', '--', '.', ':(exclude)load23_decode_diagnostic/**'], cwd=ROOT, text=True).strip():
        raise ValueError('Tracked worktree changes outside the diagnostic directory')
    if mode != 'overlap':
        subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'load23_decode_diagnostic'], cwd=ROOT, check=True)
    names = ('submission/solution.py', 'fc_out_integration/solution.py', 'fc_out_splitk4/kernel.py',
             'load23_joined/solution.py', 'persistent_decode/kernel.py', 'load23_attention/solution.py',
             'cap288_effective_length/solution.py', 'long_kv_attention/kernel.py',
             'load23_decode_diagnostic/worker.py', 'load23_decode_diagnostic/overlap.py',
             'load23_decode_diagnostic/run.py', 'load23_decode_diagnostic/profile_evidence.py',
             'load23_decode_diagnostic/review.py')
    if mode == 'joined-layout':
        names += ('load23_decode_diagnostic/layout_probe.py', 'load23_decode_diagnostic/layout_kernel.py',
                  'linear_budget/probe.py', 'linear_budget/policy.py', 'fc_out_splitk4/probe.py')
    write(folder / 'execution.json', dict(head=head, base=BASE, mode=mode,
        native_requested=os.environ.get('PROGEN_MLP_NATIVE_SO'), sources={
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in names}))
    if not os.environ.get('PROGEN_MLP_NATIVE_SO'):
        raise ValueError('Set PROGEN_MLP_NATIVE_SO to the accepted native extension')
    if mode != 'overlap' and accepted_cache_archive is None:
        raise ValueError(f'{mode} requires --accepted-cache-archive')
    if accepted_cache_archive is not None:
        seed_accepted_cache(folder, accepted_cache_archive)
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101',
               CAP288_EFFECTIVE_BATCHES='1,4,8')
    for load in LOADS:
        print('BEGIN', load, flush=True)
        from linear_budget.run import telemetry
        telemetry(folder, load + '-before')
        worker = 'overlap.py' if mode == 'overlap' else 'worker.py'
        options = ['--joined-layout'] if mode == 'joined-layout' else []
        log_path = folder / (load + '.log')
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', str(ROOT / 'load23_decode_diagnostic' / worker),
                                     '--out', str(folder / load), '--load', load, *options], cwd=ROOT,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        write(folder / (load + '-exit.json'), {'exit_code': result.returncode})
        telemetry(folder, load + '-after')
        print('END', load, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(f'{load} worker exited with {result.returncode}. See {log_path.name}')
    if mode == 'profile':
        from load23_decode_diagnostic.profile_evidence import review
        write(folder / 'paired-window.json', review(folder, write_csv=True))
    if mode == 'joined-layout':
        from load23_decode_diagnostic.layout_probe import review
        report = review(folder)
        write(folder / 'joined-layout.json', report)
        print('DECISION', report['decision'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('profile', 'overlap', 'joined-layout'), default='profile')
    parser.add_argument('--accepted-cache-archive', type=Path,
                        help='Reuse the four split-K4 artifacts from the pinned acceptance archive')
    args = parser.parse_args()
    folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive, code = folder.parent / (folder.name + '.tar'), 0
    try:
        run(folder, args.mode, args.accepted_cache_archive)
    except BaseException as exc:
        code = 1
        write(folder / 'failure.json', {'error': str(exc), 'traceback': traceback.format_exc()})
        traceback.print_exc()
    finally:
        (folder / 'exit-code.txt').write_text(str(code) + '\n')
        set_run_permissions(folder)
        with tarfile.open(archive, 'w', dereference=False) as tar:
            tar.add(folder, arcname=folder.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY', folder, flush=True)
        print('EVIDENCE_TAR', archive, flush=True)
    sys.exit(code)
