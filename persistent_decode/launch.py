"""Package this one local experiment, including failure evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from run_storage import create_run_dir, set_run_permissions


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers-screen', action='store_true')
    args = parser.parse_args()
    run = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive = run.with_suffix('.tar')
    code = 1
    try:
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
        identity = dict(head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                        status=git('status', '--porcelain'),
                        sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (ROOT/'persistent_decode').glob('*.py')})
        (run/'identity.json').write_text(json.dumps(identity, indent=2))
        if identity['branch'] != 'exp/persistent-decode-kernel' or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Expected clean persistent experiment branch')
        env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
                   PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261103')
        # Each cache belongs to this run; do not alter shared model/cache permissions.
        for key, leaf in [('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                          ('TORCH_EXTENSIONS_DIR', 'extensions')]:
            env[key] = str(run/leaf)
        with (run/'console.log').open('w') as log:
            command = [sys.executable, '-u', str(ROOT/'persistent_decode/probe.py'), str(run)]
            if args.workers_screen:
                command.append('--workers-screen')
            child = subprocess.Popen(command,
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except BaseException:
                child.terminate()
                child.wait()
                raise
    except BaseException:
        (run/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        (run/'exit-code.txt').write_text(str(code)+'\n')
        set_run_permissions(run)
        with tarfile.open(archive, 'w', dereference=False) as tar:
            tar.add(run, arcname=run.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY', run, flush=True)
        print('EVIDENCE_TAR', archive, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
