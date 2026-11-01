#!/usr/bin/env python3
"""Read-only audit of the exact nww5gv3l native-build failure archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def review(archive,output):
    with tarfile.open(archive) as t:
        files={m.name.split('/',1)[1]:t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    manifest=json.loads(files['manifest.json']);index=json.loads(files['evidence-index.json'])
    for name,digest in index.items():
        if hashlib.sha256(files[name]).hexdigest()!=digest:raise ValueError('Archive evidence changed: '+name)
    commit=manifest['identity']['commit']
    for name in ('mlp_native/runtime.py','mlp_native/native.cpp','tools/mlp_native_worker.py','tools/run_mlp_native.py'):
        blob=subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT)
        if hashlib.sha256(blob).hexdigest()!=manifest['identity']['sources'][name]:
            raise ValueError('Server source differs from Git commit: '+name)
    stdout=files['screen.stdout'].decode();env=json.loads(files['environment.json'])
    result=dict(archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        runtime_commit=commit,original_phase=json.loads(files['screen-state.json'])['phase'],
        indexed_files_checked=list(index),tunable=env['tunable'],conclusion='ENVIRONMENT_BLOCKED',
        first_compile_error=next(line for line in stdout.splitlines() if 'error:' in line),
        hipify_vendor_output_count=sum(line.startswith('/opt/dtk-25.04/include/') and
            ' -> ' in line and '[ok]' in line for line in stdout.splitlines()),
        measured_results_present=any(name in files for name in ('native-api.json','operator-results.json','mlp-results.json')))
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['conclusion']+'; phase='+result['original_phase'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();review(a.archive,a.output)
