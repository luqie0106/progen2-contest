"""Full-token gate and exploratory split-K16 versus split-K8 A/B screen; never promotes or merges."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write
from run_storage import create_run_dir, set_run_permissions
from load23_decode_diagnostic.run import seed_accepted_cache

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
TARGETS = ('load2_b8_l32_g256', 'load3_b4_l32_g512')
STAGES = ('tokens-A', 'tokens-B', 'A', 'B')
K8_ARCHIVE_SHA = 'c3a81cd70678f73329eb872edcb21509a9cca933c5daaa2430406a64525b498a'
K8_ARCHIVE_ROOT = '20261104T083749Z-exp-fc-out-splitk8-token-n6inehna'
K8_KERNELS = {
    ('8', 'partial'): ('IrAlW9k-YmZPgufeNeRoTW-Fo-ITqsslZ0QsDSg3yIg', 'cf0d1d96819affd68506c884218e989ef520e1366af6d440f77b8479854ffa88'),
    ('8', 'finish'): ('naCIrsy2SHuqzCSx5Benr-HVCxC30ukWMFUqAgyXvDc', '08c40e4d85ce7559953a515c7c94b8994628773e9012064f5eab55c61153cd50'),
    ('4', 'partial'): ('7dj1oG5_WLbVyClNM_4JoZjtGpexE6QmRScp9V97wQE', 'eb5f27eb6cdc92ed410419a47f0e9f3c23077ef00665cac786459ee06cc9c032'),
    ('4', 'finish'): ('iznBnsnoiGbZ9Fs80CBK-pLOhGwrl6CnK-PHYH0ZAUc', '58057731de999e098b415c53432779da23e8ad90358c517ef361383b7aed015e'),
}
SOURCES = ('fc_out_splitk16_screen/solution.py', 'fc_out_splitk16_screen/worker.py',
           'fc_out_splitk16_screen/run.py', 'fc_out_splitk16_screen/kernel.py', 'fc_out_splitk8_token/kernel.py',
           'fc_out_splitk8_token/solution.py',
           'fc_out_integration/solution.py', 'load23_scoped/solution.py',
           'load23_joined/solution.py', 'graph_dataflow_fusion/solution.py',
           'attention_cap288/solution.py', 'long_kv_attention/solution.py',
           'long_kv_attention/kernel.py', 'persistent_decode/kernel.py',
           'full_step_graph/solution.py', 'fc_out_splitk4/kernel.py',
           'fc_out_full/prerequisite.json', 'load23_decode_diagnostic/run.py',
           'tools/compile_recording.py', 'submission/solution.py')
POLICY = dict(base=BASE, stages=STAGES, warmup=1, repeat=3, targets=TARGETS,
              token_gate='all four full public outputs exact in both arms and all timed outputs exact',
              numerical_scope='final tokens; no intermediate tensor equality requirement',
              screen='Either changed load mean reduction >0% versus split-K8; fixed A then B, no ABBA',
              classification='fixed-order A/B only; noise and drift not controlled; no ABBA')


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def seed_k8_cache(folder, archive_path):
    archive_path = archive_path.resolve(strict=True)
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != K8_ARCHIVE_SHA:
        raise ValueError('Prior split-K8 evidence archive differs')
    saved = []
    with tarfile.open(archive_path, 'r:') as archive:
        for (batch, role), (key, expected) in K8_KERNELS.items():
            source = f'{K8_ARCHIVE_ROOT}/triton/{key}'
            dest = (folder / 'triton' / key).resolve()
            manifest = f'__grp___{role}.json'
            binary = f'_{role}.hsaco'
            group = json.load(archive.extractfile(f'{source}/{manifest}'))
            files = group['child_paths']
            code = archive.extractfile(f'{source}/{binary}').read()
            if binary not in files or hashlib.sha256(code).hexdigest() != expected:
                raise ValueError('Prior split-K8 binary differs')
            dest.mkdir(parents=True, exist_ok=False)
            for name in files:
                payload = code if name == binary else archive.extractfile(f'{source}/{name}').read()
                (dest / name).write_bytes(payload)
                files[name] = str(dest / name)
            write(dest / manifest, group)
            saved.append(dict(batch=int(batch), role=role, path=str(dest / binary), sha256=expected))
    write(folder / 'splitk8-cache.json', dict(archive=str(archive_path), sha256=K8_ARCHIVE_SHA, kernels=saved))


def review(folder):
    from full_step_graph_common import check_progress
    if read(folder / 'policy.json') != json.loads(json.dumps(POLICY)):
        raise ValueError('Policy differs')
    case_data = read(ROOT / 'public_test_data/public_cases.json')['loads']
    cases = {c['id']: c for c in case_data}
    identity = read(folder / 'execution.json')
    if identity['base'] != BASE or set(identity['sources']) != set(SOURCES):
        raise ValueError('Execution base or source identity list differs')
    for name, digest in identity['sources'].items():
        source = subprocess.check_output(['git', 'show', identity['head'] + ':' + name], cwd=ROOT)
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError('Source identity differs: ' + name)
    expected = read(ROOT / 'fc_out_full/prerequisite.json')
    samples = {c['id']: {} for c in case_data}
    for stage in STAGES:
        path = folder / stage
        if read(folder / (stage + '-exit.json'))['exit_code'] != 0:
            raise ValueError('Failed stage: ' + stage)
        arm = stage[-1] if stage.startswith('tokens') else stage[0]
        mode = 'tokens' if stage.startswith('tokens') else 'bench'
        if read(path / 'complete.json') != dict(arm=arm, mode=mode):
            raise ValueError('Incomplete stage: ' + stage)
        runtime = read(path / 'runtime.json')
        if any(runtime[k] != v for k, v in expected['runtime_identity'].items()):
            raise ValueError('Runtime identity differs')
        records = read(path / 'records.json')
        if mode == 'tokens':
            if [r['load'] for r in records] != [c['id'] for c in case_data]:
                raise ValueError('Incomplete full-token gate')
        else:
            if len(records) != 16 or [r['warmup'] for r in records] != [True, False, False, False] * 4:
                raise ValueError('Incomplete benchmark samples')
            if [r['timed'] for r in records] != [False, True, True, True] * 4:
                raise ValueError('Invalid sample phases')
            if [r['load'] for r in records] != [c['id'] for c in case_data for _ in range(4)]:
                raise ValueError('Wrong load order')
            for index, case in enumerate(case_data):
                samples[case['id']][stage] = [r['elapsed_s'] for r in records[index * 4 + 1:index * 4 + 4]]
        for row in records:
            if not math.isfinite(row['elapsed_s']) or row['elapsed_s'] <= 0:
                raise ValueError('Invalid time')
            if not row['warmup'] and row['outputs'] != cases[row['load']]['reference_outputs']:
                raise ValueError('Generated Token mismatch')
            if row['load'] in TARGETS:
                case = cases[row['load']]
                check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
                if row['fc16_active'] != (arm == 'B'):
                    raise ValueError('Split-K16 route differs')
            elif row['fc16_active']:
                raise ValueError('Split-K16 enabled for another request')
            if row['timed'] and row['capture_before'] != row['capture_after']:
                raise ValueError('Graph captured during timing')
            if row['timed'] and (not row['compile']['available'] or row['compile']['new_backend_invocations'] != 0):
                raise ValueError('Compilation observation failed')
        kernels = read(path / 'fc-out-kernels.json')
        for batch in ('4', '8'):
            for role, digest in expected['candidate_kernels'][batch].items():
                item = kernels[batch][role]['hsaco']
                if hashlib.sha256((path / item['file']).read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError('Saved fc_out binary differs')
                if arm == 'A' and item['sha256'] != K8_KERNELS[(batch, role)][1]:
                    raise ValueError('Actual split-K8 control differs from pinned evidence')
    rows = []
    for case in case_data:
        load = case['id']
        stages = samples[load]
        means = {k: statistics.mean(v) for k, v in stages.items()}
        reduction = 100 * (1 - means['B'] / means['A'])
        rows.append(dict(load=load, samples_s=stages, means_s=means,
                         reduction_pct=reduction))
    passed = [row['load'] for row in rows if row['load'] in TARGETS and row['reduction_pct'] > 0]
    return dict(decision='SCREEN_CANDIDATE' if passed else 'NO_GAIN', candidate_loads=passed, loads=rows,
                scope='four-load fixed-order A/B screen; split-K16 vs split-K8 only; not formal acceptance')


def run(folder, accepted, splitk8_archive):
    head = git('rev-parse', 'HEAD')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Tracked changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    sources = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}
    for p, digest in sources.items():
        blob = subprocess.check_output(['git', 'show', head + ':' + p], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError('Source differs: ' + p)
    write(folder / 'execution.json', dict(head=head, base=BASE, sources=sources))
    write(folder / 'policy.json', POLICY)
    seed_accepted_cache(folder, accepted)
    seed_k8_cache(folder, splitk8_archive)
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', CAP288_EFFECTIVE_BATCHES='1,4,8',
               PYTHONHASHSEED='20261101', TRITON_CACHE_DIR=str(folder / 'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(folder / 'inductor'), CAP288_EFFECTIVE_RUN=str(folder))
    for stage in STAGES:
        arm = stage[-1] if stage.startswith('tokens') else stage[0]
        mode = 'tokens' if stage.startswith('tokens') else 'bench'
        print('BEGIN', stage, flush=True)
        with (folder / (stage + '.log')).open('w') as log:
            result = subprocess.run([sys.executable, '-u', str(ROOT / 'fc_out_splitk16_screen/worker.py'),
                                     '--out', str(folder / stage), '--arm', arm, '--mode', mode],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(folder / (stage + '-exit.json'), {'exit_code': result.returncode})
        print('END', stage, result.returncode, flush=True)
        if result.returncode:
            raise ValueError('Stage failed: ' + stage)
    report = review(folder)
    write(folder / 'report.json', report)
    print('DECISION', report['decision'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--accepted-cache-archive', type=Path)
    parser.add_argument('--splitk8-cache-archive', type=Path)
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    if args.review:
        if (args.review / 'exit-code.txt').read_text().strip() != '0':
            raise SystemExit('Failed run; inspect saved evidence')
        if review(args.review) != read(args.review / 'report.json'):
            raise SystemExit('Saved report differs')
        print('FC_OUT_SPLITK16_SCREEN_OFFLINE_CHECK_PASS')
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
        archive, code = folder.parent / (folder.name + '.tar'), 0
        print('RESULT_DIRECTORY', folder, flush=True)
        try:
            if args.accepted_cache_archive is None or args.splitk8_cache_archive is None:
                raise ValueError('Expected both accepted cache archives')
            run(folder, args.accepted_cache_archive, args.splitk8_cache_archive)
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
            print('EVIDENCE_TAR', archive, flush=True)
        sys.exit(code)
