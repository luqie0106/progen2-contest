"""Frozen per-load complete Token/lifecycle gates and full Benchmark ABBA."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write
from run_storage import create_run_dir, set_run_permissions
from linear_budget.run import git, read, telemetry
from fc_out_integration.run import committed_hashes, runtime_identity
from load14_multi_token_attention.run import stage_check
from load14_load23_scoped.run import check_captures
from fc_out_full.run import validate_boundary
from load23_decode_diagnostic.run import seed_accepted_cache
from load23.confirm_policy import compare

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
ORDER = ('A1', 'B1', 'B2', 'A2')
STAGES = ('tokens-A', 'tokens-B', *ORDER)
POLICY = dict(base=BASE, order=list(ORDER), warmup=3, repeat=5,
              control='fc_out_integration', candidate='per_load_premerge',
              routes={'load1': 'retained K16', 'load2': 'split-K8',
                      'load3': 'split-K8', 'load4': 'retained K16'},
              performance='Both changed loads pooled and mirrored gains >0; strict sample separation; every pooled/mirrored regression <1%; sum decreases',
              correctness='All full and timed public Tokens, mixed lifecycle, same-capacity boundary outputs, Graph/KV and observed compile gates',
              profiler=False, automatic_retry=False, automatic_merge=False)


def check_stage(folder, stage, pre, cases):
    path = folder / stage
    mode = 'tokens' if stage.startswith('tokens') else 'bench'
    arm = stage[-1] if mode == 'tokens' else stage[0]
    if read(folder / (stage + '-exit.json'))['exit_code'] != 0:
        raise ValueError('Failed stage: ' + stage)
    raw = stage_check(path, mode, 'candidate', cases)
    check_captures(path, 'candidate')
    if runtime_identity(path, pre) != runtime_identity(folder / 'tokens-A', pre):
        raise ValueError('A/B runtime differs')
    runtime = read(path / 'runtime.json')
    if Path(runtime['entry']).name != ('fc_out_integration' if arm == 'A' else 'per_load_premerge'):
        raise ValueError('Wrong actual entry')
    meta = runtime['metadata']
    if (meta['multi_token_requests'] != [[1, 256], [4, 64]] or
            meta['joined_shapes'] != [[4, 544], [8, 288]] or
            bool(meta.get('per_load_premerge')) != (arm == 'B')):
        raise ValueError('Wrong per-load metadata')
    routes = read(path / 'per-load-routes.json')
    if not {(1, 32, 256), (8, 32, 256), (4, 32, 512)}.issubset(
            {(r['batch'], r['prefix'], r['generated']) for r in routes}):
        raise ValueError('Missing public route evidence')
    for row in routes:
        active = (row['batch'], row['prefix'], row['generated']) in ((8, 32, 256), (4, 32, 512))
        kind = ('splitk8' if arm == 'B' else 'splitk4') if active else 'native'
        if row['kind'] != kind or row['calls'] != {k: 108 if k == kind else 0 for k in ('native', 'splitk4', 'splitk8')}:
            raise ValueError('Wrong actual route calls')
    kernels = read(path / 'per-load-kernels.json')
    if set(kernels) != {'4', '8'}:
        raise ValueError('Missing kernel specializations')
    for batch, roles in kernels.items():
        for role, record in roles.items():
            item = record['hsaco']
            binary = (path / item['file']).resolve()
            if not binary.is_relative_to(path.resolve()) or hashlib.sha256(binary.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('Saved binary mismatch')
            if arm == 'A' and item['sha256'] != pre['candidate_kernels'][batch][role]:
                raise ValueError('Accepted split-K4 binary differs')
    if arm == 'B' and stage != 'tokens-B':
        previous = read(folder / 'tokens-B/per-load-kernels.json')
        if any(kernels[b][r]['hsaco']['sha256'] != previous[b][r]['hsaco']['sha256']
               for b in kernels for r in kernels[b]):
            raise ValueError('Candidate binary differs across stages; inspect')
    if mode == 'tokens':
        # Both arms already have exact-request dispatch, so both must invalidate
        # the single-step Graph when an equal-capacity request changes route.
        validate_boundary(read(path / 'boundary.json'), 'B', read(folder / 'tokens-A/boundary.json'))
    return raw


def review(folder):
    if read(folder / 'policy.json') != POLICY:
        raise ValueError('Frozen policy differs')
    identity = read(folder / 'identity.json')
    if identity['base'] != BASE or committed_hashes(identity['head'], identity['sources']) != identity['sources']:
        raise ValueError('Executed source identity differs')
    pre = read(folder / 'prerequisite.json')
    if pre != read(ROOT / 'fc_out_full/prerequisite.json'):
        raise ValueError('Prerequisite differs')
    cases = read(folder / 'cases.json')['loads']
    if cases != read(ROOT / 'public_test_data/public_cases.json')['loads']:
        raise ValueError('Public cases differ')
    raws = {s: check_stage(folder, s, pre, cases) for s in STAGES}
    if [r['outputs'] for r in read(folder / 'tokens-A/lifecycle.json')] != [r['outputs'] for r in read(folder / 'tokens-B/lifecycle.json')]:
        raise ValueError('Mixed lifecycle outputs differ')
    samples = {c['id']: {s: [r['time_s'] for r in raws[s]['loads'][i]['runs']] for s in ORDER}
               for i, c in enumerate(cases)}
    result = compare(samples, 'A', 'B', {1: 0, 2: 0}, (1, 2))
    return dict(decision='PERFORMANCE_PASS_PENDING_REVIEW' if result['passed'] else 'NO_GO',
                comparison=result, merge='NOT_DONE', official_score='NOT_MEASURED')


def run(folder, accepted):
    head = git('rev-parse', 'HEAD')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Tracked changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    # Freeze all original integration files, including public_test and timer.
    original = git('ls-tree', '-r', '--name-only', BASE).splitlines()
    subprocess.run(['git', 'diff', '--quiet', BASE, head, '--', *original], cwd=ROOT, check=True)
    prefixes = ('per_load_premerge/', 'positive_load_candidates/', 'fc_out_splitk8_token/')
    # Reuse the existing relevant computation manifest, not its old branch gate.
    names = set(read(ROOT / 'fc_out_full/prerequisite.json')['reference_source_sha256'])
    names.update(p for p in git('ls-files').splitlines() if p.endswith(('.py', '.cpp', '.json'))
                 and (p.startswith(prefixes) or p.startswith(('fc_out_integration/', 'load14_load23_scoped/',
                      'load14_multi_token_attention/', 'multi_token_verification/', 'fc_out_full/',
                      'fc_out_splitk4/', 'load23_subset/', 'load23_scoped/', 'load23_joined/',
                      'long_kv_attention/', 'cap288_effective_length/'))))
    names.update(('public_test.py', 'tools/benchmark_inference.py', 'tools/run_storage.py',
                  'tools/multi_token_full.py', 'public_test_data/public_cases.json'))
    sources = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in names}
    if committed_hashes(head, sources) != sources:
        raise ValueError('Source differs from executed commit')
    write(folder / 'identity.json', dict(head=head, base=BASE, sources=sources,
          status=git('status', '--porcelain')))
    write(folder / 'policy.json', POLICY)
    pre = read(ROOT / 'fc_out_full/prerequisite.json')
    write(folder / 'prerequisite.json', pre)
    (folder / 'cases.json').write_bytes((ROOT / 'public_test_data/public_cases.json').read_bytes())
    seed_accepted_cache(folder, accepted)
    env = dict(os.environ, CAP288_EFFECTIVE_RUN=str(folder), CAP288_EFFECTIVE_BATCHES='1,4,8',
               PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0', PROGEN_QK_JOINT_ROPE='1',
               PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261103', TRITON_CACHE_DIR=str(folder / 'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(folder / 'inductor'))
    cases = read(folder / 'cases.json')['loads']
    for stage in STAGES:
        if git('rev-parse', 'HEAD') != head or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Source changed')
        arm = stage[-1] if stage.startswith('tokens') else stage[0]
        mode = 'tokens' if stage.startswith('tokens') else 'bench'
        telemetry(folder, stage + '-before')
        print('START', stage, flush=True)
        with (folder / (stage + '.log')).open('w') as log:
            process = subprocess.run([sys.executable, '-u', str(ROOT / 'per_load_premerge/worker.py'),
                '--out', str(folder / stage), '--arm', arm, '--mode', mode], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT)
        write(folder / (stage + '-exit.json'), dict(exit_code=process.returncode))
        print('FINISH', stage, process.returncode, flush=True)
        if process.returncode:
            raise ValueError('Worker failed: ' + stage)
        check_stage(folder, stage, pre, cases)
    write(folder / 'report.json', review(folder))
    print('DECISION', read(folder / 'report.json')['decision'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--accepted-cache-archive', type=Path)
    p.add_argument('--review', type=Path)
    args = p.parse_args()
    if args.review:
        if (args.review / 'exit-code.txt').read_text().strip() != '0' or review(args.review) != read(args.review / 'report.json'):
            raise SystemExit('Failed or inconsistent run; inspect evidence')
        print('PER_LOAD_PREMERGE_OFFLINE_CHECK_PASS')
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
        archive, code = folder.with_suffix('.tar'), 0
        print('RESULT_DIRECTORY', folder, flush=True)
        try:
            if args.accepted_cache_archive is None:
                raise ValueError('Require --accepted-cache-archive')
            run(folder, args.accepted_cache_archive)
        except BaseException:
            code = 1
            write(folder / 'failure.json', dict(traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            (folder / 'exit-code.txt').write_text(str(code) + '\n')
            set_run_permissions(folder)
            with tarfile.open(archive, 'w', dereference=False) as tar:
                tar.add(folder, arcname=folder.name)
            archive.chmod(0o777)
            print('EVIDENCE_TAR', archive, flush=True)
        sys.exit(code)
