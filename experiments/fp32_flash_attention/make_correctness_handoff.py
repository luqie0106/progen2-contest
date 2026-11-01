#!/usr/bin/env python3
"""Build a self-contained browser-terminal command from a clean committed branch."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
import zlib


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=Path(__file__).resolve().parent
    repo=source.parents[1]
    def git(*argv):
        return subprocess.check_output(['git',*argv],cwd=repo,text=True).strip()
    if git('status','--porcelain=v1','--untracked-files=all'):
        parser.error('Commit source/report changes before building the handoff')
    files={name:(source/name).read_text() for name in
           ['run_correctness.py','fp32_forward.py','probe_layout.py','NUMERICAL_PROTOCOL.md']}
    identity=dict(experiment_commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                  integration_ref=git('rev-parse','integration/fp32-optimized'),
                  files={name:hashlib.sha256(value.encode()).hexdigest() for name,value in files.items()},
                  scope='Unpushed independent operator correctness prototype; no integration or timing')
    files['handoff_identity.json']=json.dumps(identity,indent=2)+'\n'
    payload=base64.b64encode(zlib.compress(json.dumps(files).encode(),level=9)).decode()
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
bundle_dir=$(mktemp -d "$artifact_root/correctness-bundle.XXXXXXXX")
FP32_BUNDLE_DIR="$bundle_dir" /opt/conda/bin/python -B - <<'FP32_CORRECTNESS_BOOTSTRAP'
import base64, hashlib, json, os, pathlib, subprocess, sys, zlib
payload = """
'''+textwrap.fill(payload,76)+'''
"""
files = json.loads(zlib.decompress(base64.b64decode(payload)))
expected = {'run_correctness.py', 'fp32_forward.py', 'probe_layout.py',
            'NUMERICAL_PROTOCOL.md', 'handoff_identity.json'}
assert set(files) == expected
bundle = pathlib.Path(os.environ['FP32_BUNDLE_DIR']).resolve(strict=True)
home = pathlib.Path('/public/home/xdzs2026_b0651').resolve(strict=True)
assert bundle.is_relative_to(home)
identity = json.loads(files['handoff_identity.json'])
for name, text in files.items():
    if name != 'handoff_identity.json':
        assert hashlib.sha256(text.encode()).hexdigest() == identity['files'][name]
    with (bundle/name).open('x') as stream:
        stream.write(text)
print('BUNDLE=' + str(bundle), flush=True)
print('EXPERIMENT_COMMIT=' + identity['experiment_commit'], flush=True)
subprocess.run([sys.executable, '-B', str(bundle/'run_correctness.py'),
                '--repo', str(pathlib.Path.cwd())], check=True)
FP32_CORRECTNESS_BOOTSTRAP
'''
    args.output.write_text(command)
    print(json.dumps(identity,indent=2))


if __name__=='__main__':
    main()
