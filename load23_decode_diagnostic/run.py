"""Run two independent real-request diagnostic processes and retain evidence."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions
from mlp_native_common import write

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
LOADS = ('load2_b8_l32_g256', 'load3_b4_l32_g512')


def run(folder, mode):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(folder / 'execution.json', dict(head=head, base=BASE, mode=mode,
                                          native_requested=os.environ.get('PROGEN_MLP_NATIVE_SO')))
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    changed = subprocess.check_output(['git', 'diff', '--name-only', BASE, 'HEAD'], cwd=ROOT, text=True).splitlines()
    if any(not p.startswith('load23_decode_diagnostic/') for p in changed):
        raise ValueError('Execution tree differs from diagnostic base')
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no', '--', '.', ':(exclude)load23_decode_diagnostic/**'], cwd=ROOT, text=True).strip():
        raise ValueError('Tracked worktree changes outside the diagnostic directory')
    if mode == 'profile':
        subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'load23_decode_diagnostic'], cwd=ROOT, check=True)
    names = ('submission/solution.py', 'fc_out_integration/solution.py', 'fc_out_splitk4/kernel.py',
             'load23_joined/solution.py', 'persistent_decode/kernel.py', 'load23_attention/solution.py',
             'cap288_effective_length/solution.py', 'long_kv_attention/kernel.py',
             'load23_decode_diagnostic/worker.py', 'load23_decode_diagnostic/overlap.py',
             'load23_decode_diagnostic/run.py', 'load23_decode_diagnostic/profile_evidence.py',
             'load23_decode_diagnostic/review.py')
    write(folder / 'execution.json', dict(head=head, base=BASE, mode=mode,
        native_requested=os.environ.get('PROGEN_MLP_NATIVE_SO'), sources={
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in names}))
    if not os.environ.get('PROGEN_MLP_NATIVE_SO'):
        raise ValueError('Set PROGEN_MLP_NATIVE_SO to the accepted native extension')
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101',
               CAP288_EFFECTIVE_BATCHES='1,4,8')
    for load in LOADS:
        print('BEGIN', load, flush=True)
        from linear_budget.run import telemetry
        telemetry(folder, load + '-before')
        worker = 'worker.py' if mode == 'profile' else 'overlap.py'
        with (folder / (load + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', str(ROOT / 'load23_decode_diagnostic' / worker),
                                     '--out', str(folder / load), '--load', load], cwd=ROOT,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        write(folder / (load + '-exit.json'), {'exit_code': result.returncode})
        telemetry(folder, load + '-after')
        print('END', load, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError('Worker failed; retain its log and stop')
    if mode == 'profile':
        from profile_evidence import review
        write(folder / 'paired-window.json', review(folder, write_csv=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('profile', 'overlap'), default='profile')
    args = parser.parse_args()
    folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive, code = folder.parent / (folder.name + '.tar'), 0
    try:
        run(folder, args.mode)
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
