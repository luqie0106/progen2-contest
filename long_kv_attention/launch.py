"""Run the local gate once and package evidence on success or failure."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from run_storage import create_run_dir, set_run_permissions

run = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
archive = run.parent/(run.name+'.tar')
code = 1
try:
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    identity = {'head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
                'status': git('status', '--porcelain'),
                'tracked_status': git('status', '--porcelain', '--untracked-files=no'),
                'sources': {}}
    for p in ('long_kv_attention/kernel.py', 'long_kv_attention/local_probe.py',
              'attention_cap288/solution.py', 'attention_cap288/kernel.py'):
        identity['sources'][p] = hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    (run/'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    if identity['branch'] != 'exp/long-kv-attention' or identity['tracked_status']:
        raise ValueError('Expected exp/long-kv-attention with no tracked changes')
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    with (run/'console.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT/'long_kv_attention/local_probe.py'),
                                    str(run/'local-probe.json')], cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
finally:
    (run/'exit-code.txt').write_text(str(code)+'\n')
    set_run_permissions(run)
    with tarfile.open(archive, 'w', dereference=False) as tar:
        tar.add(run, arcname=run.name)
    archive.chmod(0o777)
    print('RESULT_DIRECTORY', run, flush=True)
    print('EVIDENCE_TAR', archive, flush=True)
sys.exit(code)
