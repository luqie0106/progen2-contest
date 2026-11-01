"""POSIX supervisor: one worker process group, bounded termination, partial archive."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time


def stop_group(pid):
    # Also clean up compiler grandchildren when the worker has already exited.
    try:
        os.killpg(pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic()+10
    while time.monotonic()<deadline:
        try:
            os.killpg(pid,0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(pid,signal.SIGKILL)
    except ProcessLookupError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('--output-root',type=Path,default=Path('/root/attention-out-proj-results'))
    a = p.parse_args()
    if os.name!='posix':
        p.error('POSIX process groups required')
    out = a.output_root/('decode-gemv-formal-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,str(Path(__file__).with_name('run.py')),
               '--capture-run',str(a.capture.resolve()),'--output',str(out.resolve()/'result')]
    process = None
    meta = dict(status='starting',command=command,timeout_seconds=300,termination_grace_seconds=10,
                performance_authorized=False)
    rc = 1
    def interrupted(signum,frame):
        raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    try:
        with (out/'driver.log').open('w') as log:
            process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            meta.update(status='running',pid=process.pid,process_group=process.pid)
            (out/'process.json').write_text(json.dumps(meta,indent=2))
            rc = process.wait(timeout=300)
            meta['status'] = 'worker_exited'
    except subprocess.TimeoutExpired:
        rc = 124
        meta['status'] = 'hard_timeout'
    except InterruptedError as exc:
        rc = 130
        meta.update(status='interrupted',error=repr(exc))
    except BaseException as exc:
        meta.update(status='supervisor_failed',error=repr(exc))
    finally:
        # Ignore further soft signals during bounded cleanup and archival.
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        if process is not None:
            stop_group(process.pid)
            process.wait()
            meta['worker_returncode'] = process.returncode
        report_path = out/'result/report.json'
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text())
                meta['worker_status'] = report['status']
                meta['completed'] = report.get('completed',False)
            except (ValueError,KeyError):
                meta['worker_status'] = 'unreadable_partial_report'
        else:
            meta['worker_status'] = 'missing_report'
        meta['exitcode'] = rc
        # Hard timeout/interruption overrides any partial survivor claims.
        meta['reviewable_complete'] = (rc==0 and meta.get('completed',False)
                                      and meta['worker_status'] in ('numerical_failed','reference_unstable',
                                                                    'numerical_passed_pending_review'))
        (out/'process.json').write_text(json.dumps(meta,indent=2))
        (out/'exitcode').write_text(str(rc)+'\n')
        archive = out.parent/(out.name+'.tar.gz')
        with tarfile.open(archive,'x:gz') as tar:
            tar.add(out,arcname=out.name)
        print('SHA256:',hashlib.sha256(archive.read_bytes()).hexdigest())
        print('Exit code:',rc)
        print('Status:',meta)
        print('Return:',archive)
    return rc if rc>=0 else 128-rc


if __name__=='__main__':
    sys.exit(main())
