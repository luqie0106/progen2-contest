"""Combined full-token gate and formal four-load ABBA; never promotes or merges."""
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
LOAD1 = 'load1_b1_l32_g256'
STAGES = ('tokens-A', 'tokens-B', 'A1', 'B1', 'B2', 'A2')
SOURCES = ('w16a32_load1_graph/solution.py', 'w16a32_load1_graph/worker.py', 'w16a32_load1_graph/run.py',
           'w16a32/solution.py', 'w16a32/kernel.py', 'load14_verify_graph/solution.py',
           'multi_token_verification/lookup.py', 'multi_token_verification/batched.py',
           'multi_token_verification/solution.py', 'tools/multi_token_full.py', 'load23/confirm_policy.py', 'load23_scoped/config.py', 'load23_subset/config.py',
           'fc_out_integration/solution.py', 'load23_scoped/solution.py',
           'load23_joined/solution.py', 'graph_dataflow_fusion/solution.py',
           'attention_cap288/solution.py', 'long_kv_attention/solution.py',
           'long_kv_attention/kernel.py', 'persistent_decode/kernel.py',
           'full_step_graph/solution.py', 'fc_out_splitk4/kernel.py',
           'fc_out_full/prerequisite.json', 'load23_decode_diagnostic/run.py',
           'tools/compile_recording.py', 'submission/solution.py')
POLICY = dict(base=BASE, stages=STAGES, warmup=3, repeat=5, targets=TARGETS + (LOAD1,),
              token_gate='all four full public outputs exact in both arms and all timed outputs exact',
              numerical_scope='final tokens; no intermediate tensor equality requirement',
              gate='Load1/2/3 each >=1% mean reduction, both mirrors positive, strict sample separation; every load pooled and each mirror regression <1%; sum of means decreases',
              classification='formal ABBA; merge remains a manual decision')


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def review(folder):
    from full_step_graph_common import check_progress
    from tools.multi_token_full import check_metrics
    from load23.confirm_policy import compare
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
            if len(records) != 32 or [r['warmup'] for r in records] != [True] * 3 + [False] * 5 + [True] * 3 + [False] * 5 + [True] * 3 + [False] * 5 + [True] * 3 + [False] * 5:
                raise ValueError('Incomplete benchmark samples')
            if [r['timed'] for r in records] != ([False] * 3 + [True] * 5) * 4:
                raise ValueError('Invalid sample phases')
            if [r['load'] for r in records] != [c['id'] for c in case_data for _ in range(8)]:
                raise ValueError('Wrong load order')
            for index, case in enumerate(case_data):
                samples[case['id']][stage] = [r['elapsed_s'] for r in records[index * 8 + 3:index * 8 + 8]]
        for row in records:
            if not math.isfinite(row['elapsed_s']) or row['elapsed_s'] <= 0:
                raise ValueError('Invalid time')
            if not row['warmup'] and row['outputs'] != cases[row['load']]['reference_outputs']:
                raise ValueError('Generated Token mismatch')
            case = cases[row['load']]
            if row['load'] in TARGETS:
                check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
                if row['w16_active'] != (arm == 'B'):
                    raise ValueError('W16A32 route differs')
            elif row['w16_active']:
                raise ValueError('W16A32 enabled for another request')
            elif not row['warmup']:
                if row['route'] != ('verify-graph' if arm == 'B' and row['load'] == LOAD1 else 'multi-k16'):
                    raise ValueError('Load1/4 route differs')
                check_metrics(row['diagnostics']['metrics'], case['batch_size'], case['prefix_tokens'], case['new_tokens'], 16)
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
                if arm == 'A' and item['sha256'] != digest:
                    raise ValueError('Accepted split-K4 binary differs')
    rows = []
    for case in case_data:
        load = case['id']
        stages = samples[load]
        means = {k: statistics.mean(v) for k, v in stages.items()}
        reduction = 100 * (1 - statistics.mean(stages['B1'] + stages['B2']) /
                           statistics.mean(stages['A1'] + stages['A2']))
        mirrors = [100 * (1 - means['B' + i] / means['A' + i]) for i in ('1', '2')]
        rows.append(dict(load=load, samples_s=stages, means_s=means,
                         reduction_pct=reduction, mirrors_pct=mirrors))
    ordered = {case['id']: samples[case['id']] for case in case_data}
    gate = compare(ordered, 'A', 'B', {0: 1, 1: 1, 2: 1}, (0, 1, 2))
    return dict(decision='PERFORMANCE_PASS_PENDING_MERGE_DECISION' if gate['passed'] else 'NO_GO',
                comparison=gate, loads=rows, merge='NOT_DONE', official_score='NOT_MEASURED')


def run(folder, accepted):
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
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', CAP288_EFFECTIVE_BATCHES='1,4,8',
               PYTHONHASHSEED='20261101', TRITON_CACHE_DIR=str(folder / 'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(folder / 'inductor'), CAP288_EFFECTIVE_RUN=str(folder))
    for stage in STAGES:
        arm = stage[-1] if stage.startswith('tokens') else stage[0]
        mode = 'tokens' if stage.startswith('tokens') else 'bench'
        print('BEGIN', stage, flush=True)
        with (folder / (stage + '.log')).open('w') as log:
            result = subprocess.run([sys.executable, '-u', str(ROOT / 'w16a32_load1_graph/worker.py'),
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
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    if args.review:
        if (args.review / 'exit-code.txt').read_text().strip() != '0':
            raise SystemExit('Failed run; inspect saved evidence')
        if review(args.review) != read(args.review / 'report.json'):
            raise SystemExit('Saved report differs')
        print('W16A32_LOAD1_GRAPH_ABBA_OFFLINE_CHECK_PASS')
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
        archive, code = folder.parent / (folder.name + '.tar'), 0
        print('RESULT_DIRECTORY', folder, flush=True)
        try:
            if args.accepted_cache_archive is None or not args.accepted_cache_archive.is_file():
                raise ValueError('Expected --accepted-cache-archive to be the accepted .tar file')
            run(folder, args.accepted_cache_archive)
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
