"""Run the existing screen and package its evidence on success or failure."""
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from run_storage import create_run_dir, set_run_permissions

results = Path('/public/home/xdzs2026_b0651/results')
run = create_run_dir(results, ROOT)
archive = run.parent / (run.name + '.tar')
code = 1
try:
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    (run / 'revision.txt').write_text(revision + '\n')
    with (run / 'console.log').open('w') as log:
        command = [sys.executable, '-u', str(ROOT / 'tools/screen_full_prefill.py'), str(run / 'screen')]
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
finally:
    (run / 'exit-code.txt').write_text(str(code) + '\n')
    set_run_permissions(run)
    with tarfile.open(archive, 'w', dereference=False) as tar:
        tar.add(run, arcname=run.name)
    archive.chmod(0o777)
    print('RESULT_DIRECTORY', run, flush=True)
    print('EVIDENCE_TAR', archive, flush=True)
sys.exit(code)
