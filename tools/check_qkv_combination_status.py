#!/usr/bin/env python3
"""Real-Git regression for server artifacts, source edits and unknown files."""
from pathlib import Path
import subprocess
import tempfile
from qkv_combination_status import validate_workspace_status, validate_benchmark_status

BRANCH = 'exp/qkv-fp32-optimized'


def rejected(call, *args):
    try:
        call(*args)
    except ValueError:
        return
    raise AssertionError('Unexpectedly accepted changed source/workspace')


def main():
    with tempfile.TemporaryDirectory(prefix='qkv-status-') as directory:
        root = Path(directory)
        def git(*args):
            return subprocess.check_output(['git','-C',directory,*args],text=True,stderr=subprocess.PIPE).strip()
        git('init','-b',BRANCH)
        (root/'model.py').write_text('original\n')
        git('add','model.py')
        git('-c','user.name=Status Check','-c','user.email=check@example.invalid',
            'commit','-m','fixture')
        validate_workspace_status(git('status','--porcelain'))
        # Reproduce all six paths from the actual failed server manifest.
        (root/'checkpoints').symlink_to('external-model-weights')
        for name in ('fixed-attention-results.tar.gz','low-precision-evidence.tar.gz',
                     'precision-point-results.tar.gz','precision-review-results.tar.gz',
                     'tunableop_results0.csv'):
            (root/name).write_bytes(b'fixture')
        expected = git('status','--porcelain')
        validate_workspace_status(expected)
        validate_benchmark_status(git('status','--short','--branch'),BRANCH,expected)
        # Upstream-tracking branch header is also accepted, with identical workspace.
        validate_benchmark_status('## '+BRANCH+'...origin/'+BRANCH+'\n'+expected,BRANCH,expected)
        (root/'model.py').write_text('changed\n')
        rejected(validate_workspace_status,git('status','--porcelain'))
        rejected(validate_benchmark_status,git('status','--short','--branch'),BRANCH,expected)
        git('add','model.py')
        rejected(validate_workspace_status,git('status','--porcelain'))
        git('restore','--staged','model.py')
        (root/'model.py').write_text('original\n')
        for name in ('unexpected.py','unexpected.tar.gz','extra.csv'):
            path=root/name; path.write_text('unreviewed\n')
            rejected(validate_workspace_status,git('status','--porcelain'))
            path.unlink()
        rejected(validate_benchmark_status,'## other\n'+expected,BRANCH,expected)
        rejected(validate_benchmark_status,'## '+BRANCH,BRANCH,expected)
        rejected(validate_workspace_status,' M tunableop_results0.csv')
    print('PASS: actual Git statuses accept the six observed untracked artifacts; reject tracked/staged edits, unknown files, branch mismatch and workspace changes')


if __name__ == '__main__':
    main()
