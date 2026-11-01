#!/usr/bin/env python3
"""Create a self-contained browser-terminal pre-scale correctness handoff, without push."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
import zlib
from run_prescale import SOURCE_SHA, TENSOR_SHA, FILES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    experiment=here
    repo=experiment.parents[1]
    def git(*argv):return subprocess.check_output(['git',*argv],cwd=repo,text=True).strip()
    if git('branch','--show-current')!='feat/fp32-flash-attention':parser.error('Wrong branch')
    if git('status','--porcelain=v1','--untracked-files=all'):parser.error('Commit candidate source before handoff')
    files={name:((here/'diagnose'/name) if name=='resource_preflight.py' else here/name).read_text() for name in FILES}
    for name,digest in SOURCE_SHA.items():
        payload=(experiment/name).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==digest,name
        files[name]=payload.decode()
    identity=dict(candidate_commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                  original_commit='ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a',
                  diagnosis_review_commit='403dfa7f1bf5fae94b730fb8bad2e4f0cf1bb338',
                  source_tensor_sha256=TENSOR_SHA,
                  files={name:hashlib.sha256(text.encode()).hexdigest() for name,text in files.items()},
                  scope='one pre-scale candidate; saved failure replay then frozen185; no performance or integration')
    files['handoff_identity.json']=json.dumps(identity,indent=2)+'\n'
    payload=base64.b64encode(zlib.compress(json.dumps(files).encode(),9)).decode()
    command='''set -eu
cd /root/progen2-contest
git status --short --branch
repo_path=$(pwd -P)
case "$repo_path" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: repository is outside persistent home'; exit 1 ;;
esac
artifact_root=$(cd data/fp32-flash-attention && pwd -P)
case "$artifact_root" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: artifacts are outside persistent home'; exit 1 ;;
esac
bundle_dir=$(mktemp -d "$artifact_root/prescale-bundle.XXXXXXXX")
FP32_BUNDLE_DIR="$bundle_dir" /opt/conda/bin/python -B - <<'FP32_DIAGNOSE_BOOTSTRAP'
import base64, hashlib, json, os, pathlib, subprocess, sys, zlib
payload = """
'''+textwrap.fill(payload,76)+'''
"""
files=json.loads(zlib.decompress(base64.b64decode(payload)))
expected={'run_correctness.py', 'handoff_identity.json', 'resource_preflight.py', 'fp32_prescale.py', 'run_prescale.py', 'fp32_forward.py', 'probe_layout.py', 'NUMERICAL_PROTOCOL.md'}
assert set(files)==expected
bundle=pathlib.Path(os.environ['FP32_BUNDLE_DIR']).resolve(strict=True)
assert bundle.is_relative_to(pathlib.Path('/public/home/xdzs2026_b0651').resolve(strict=True))
identity=json.loads(files['handoff_identity.json'])
for name,text in files.items():
    if name!='handoff_identity.json':assert hashlib.sha256(text.encode()).hexdigest()==identity['files'][name]
    with (bundle/name).open('x') as stream:stream.write(text)
print('BUNDLE='+str(bundle),flush=True)
print('CANDIDATE_COMMIT='+identity['candidate_commit'],flush=True)
subprocess.run([sys.executable,'-B',str(bundle/'run_prescale.py'),'--repo',str(pathlib.Path.cwd())],check=True)
FP32_DIAGNOSE_BOOTSTRAP
'''
    args.output.write_text(command)
    print(json.dumps(identity,indent=2))


if __name__=='__main__':main()
