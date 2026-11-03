"""One local gate, then (only on pass) existing full gates and mirrored screen."""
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
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from run_storage import create_run_dir, set_run_permissions
from load23.policy import BASE, ORDER, POLICY, summarize
from long_kv_attention.run_screen import stage_check


def read(p): return json.loads(p.read_text())
def write(p, v): p.write_text(json.dumps(v, indent=2, allow_nan=False)+'\n')
def git(*a): return subprocess.check_output(['git', *a], cwd=ROOT, text=True).strip()


def run(folder, variant, local_only):
    head = git('rev-parse', 'HEAD')
    if git('status', '--porcelain', '--untracked-files=no'): raise ValueError('Tracked source changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    changed = git('diff', '--name-only', BASE, head).splitlines()
    if any(not p.startswith(('load23/', 'load23_joined/', 'load23_attention/', 'persistent_decode/')) for p in changed):
        raise ValueError('Existing control source differs from frozen base')
    sources = [p for p in git('ls-files').splitlines() if p.endswith(('.py', '.cpp', '.h')) and p.startswith((
        'load23', 'persistent_decode/', 'long_kv_attention/', 'attention_cap288/', 'joined_',
        'graph_dataflow', 'compiled_decode_tail/', 'cross_module_gemm/', 'full_step_graph/', 'mlp_native/', 'tools/'))]
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    write(folder/'identity.json', dict(head=head, base=BASE, branch=git('branch', '--show-current'), sources=hashes))
    write(folder/'policy.json', POLICY)
    (folder/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')

    def invoke(stage, command):
        if git('rev-parse', 'HEAD') != head or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Sources changed during experiment')
        print('START', stage, flush=True)
        with (folder/(stage+'.log')).open('w') as log:
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(folder/(stage+'-exit.json'), dict(exit_code=completed.returncode))
        print('FINISH', stage, completed.returncode, flush=True)
        if completed.returncode: raise ValueError('Worker failed: '+stage+'; inspect its log')

    invoke('local', [sys.executable, '-u', str(ROOT/'load23/local.py'), '--out', str(folder), '--variant', variant])
    local = read(folder/'local.json')
    if local['decision'] != 'LOCAL_PASS' or local_only:
        write(folder/'report.json', dict(decision=local['decision'], full_generation='NOT_RUN', variant=variant))
        return
    cases = read(folder/'cases.json')['loads']
    anchor = None
    for stage in ('tokens-A', 'tokens-C', *ORDER):
        side = 'A' if stage in ('tokens-A', 'A1', 'A2') else 'B'
        mode = 'tokens' if stage.startswith('tokens-') else 'bench'
        invoke(stage, [sys.executable, '-u', str(ROOT/'load23/worker.py'), '--out', str(folder/stage),
                       '--variant', variant, '--side', side, '--mode', mode])
        stage_check(folder/stage, mode, 'candidate', cases)
        runtime = read(folder/stage/'runtime.json')
        environment = read(folder/stage/'environment-before.json')
        after = read(folder/stage/'environment-after.json')
        extension = read(folder/stage/'native-extension.json')
        env_keys = ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries')
        # Library discovery/model loading may legitimately load additional libraries.
        # Compare precision/runtime flags within a worker and actual loaded libraries
        # after initialization across workers; do not mistake lazy loading for drift.
        if any(environment[k] != after[k] for k in env_keys if k != 'loaded_libraries'):
            raise ValueError('Runtime environment changed')
        identity = dict(runtime={k: runtime[k] for k in ('assets', 'tokenizer_sha256', 'model_source_sha256', 'native')},
                        environment={k: after[k] for k in env_keys}, extension_sha256=extension['sha256'])
        if anchor is None: anchor = identity
        elif identity != anchor: raise ValueError('Model/runtime/native identity differs between stages')
    samples = {}
    for i, case in enumerate(cases):
        samples[case['id']] = {}
        for stage in ORDER:
            raw = stage_check(folder/stage, 'bench', 'candidate', cases)
            samples[case['id']][stage] = [r['time_s'] for r in raw['loads'][i]['runs']]
    report = summarize(samples, variant)
    write(folder/'report.json', report)
    print('DECISION', report['decision'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=('joined', 'attention'))
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive = folder.parent/(folder.name+'.tar')
    code = 0
    try:
        run(folder, args.variant, args.local_only)
    except Exception as exc:
        code = 1
        write(folder/'failure.json', dict(decision='STOPPED', error=str(exc), traceback=traceback.format_exc()))
        traceback.print_exc()
    finally:
        (folder/'exit-code.txt').write_text(str(code)+'\n')
        set_run_permissions(folder)
        with tarfile.open(archive, 'w', dereference=False) as tar: tar.add(folder, arcname=folder.name)
        archive.chmod(0o777)
        print('EVIDENCE_TAR', archive, flush=True)
    sys.exit(code)
