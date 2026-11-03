"""Frozen fc_out bias-epilogue experiment, ending at the first failed gate."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from run_storage import create_run_dir, set_run_permissions
from mlp_native_common import write
from long_kv_attention.run_screen import stage_check
from fc_out_bias_epilogue.probe import BATCHES

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
POLICY = dict(base=BASE, batches=list(BATCHES), layers=27, decode_steps=3,
              numerical_rtol=1e-4, numerical_atol=1e-5, local_samples=20,
              local_rule='Median of 81 real fc_out calls across 27 layers decreases per eligible batch; all numerical, fusion and Graph gates pass',
              batch_dispatch='Frozen from local measurements, before full Token gate; only public batch',
              screen=['A0', 'B0'], confirmation=['A1', 'B1', 'B2', 'A2'], warmup=3, repeat=5,
              generation_rule='Each modified public load improves; unchanged loads regress <1%; sum of four means decreases; confirmation has both mirrored modified-load pairs improve',
              profiler=False, automatic_retry=False, automatic_merge=False)


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def summarize(raws, stages, batches):
    rows = []
    for index in range(4):
        load = raws[stages[0]]['loads'][index]
        samples = {s: [r['time_s'] for r in raws[s]['loads'][index]['runs']] for s in stages}
        a = statistics.mean([x for s in stages if s.startswith('A') for x in samples[s]])
        b = statistics.mean([x for s in stages if s.startswith('B') for x in samples[s]])
        modified = load['batch_size'] in batches
        reduction = 100*(1-b/a)
        passed = reduction > (0 if modified else -1)
        if stages == POLICY['confirmation'] and modified:
            passed = passed and all(statistics.mean(samples['B'+n]) < statistics.mean(samples['A'+n]) for n in ('1', '2'))
        rows.append(dict(load=load['load_id'], modified=modified, control_s=a, candidate_s=b,
                         reduction_pct=reduction, samples_s=samples, passed=passed))
    a = sum(r['control_s'] for r in rows)
    b = sum(r['candidate_s'] for r in rows)
    return dict(positive=any(r['modified'] for r in rows) and all(r['passed'] for r in rows) and b < a,
                loads=rows, control_total_s=a, candidate_total_s=b, total_reduction_pct=100*(1-b/a),
                equal_weight_mean_speedup_pct=statistics.mean(100*(r['control_s']/r['candidate_s']-1) for r in rows))


def experiment(run):
    head = git('rev-parse', 'HEAD')
    controls = ['submission', 'long_kv_attention', 'attention_cap288', 'joined_inductor_dataflow_tail',
                'joined_gemm_inductor', 'graph_dataflow_compiled_tail', 'graph_dataflow_fusion',
                'compiled_decode_tail', 'cross_module_gemm', 'full_step_graph', 'mlp_native',
                'mlp_block_dispatch', 'mlp_native_decode_only/core.py', 'progen2/models',
                'public_test.py', 'tools/benchmark_inference.py', 'tools/bench_joined_gemm_inductor.py']
    write(run/'identity.json', dict(head=head, base=BASE, branch=git('branch', '--show-current'),
          status=git('status', '--porcelain'),
          sources={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                   for p in git('ls-files', 'fc_out_bias_epilogue', *controls).splitlines()
                   if (ROOT/p).is_file() and (ROOT/p).suffix in ('.py', '.cpp')}))
    write(run/'policy.json', POLICY)
    if git('branch', '--show-current') != 'exp/fc-out-bias-epilogue' or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Expected clean fc_out experiment branch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    subprocess.run(['git', 'diff', '--quiet', BASE, head, '--', *controls], cwd=ROOT, check=True)
    (run/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(run/'cases.json')['loads']
    env = dict(os.environ, FC_OUT_BIAS_RUN=str(run), PYTORCH_TUNABLEOP_ENABLED='0',
               PYTORCH_TUNABLEOP_TUNING='0', PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1',
               PYTHONHASHSEED='20261103', TRITON_CACHE_DIR=str(run/'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'))
    processes = []

    def invoke(stage, command):
        print('START', stage, flush=True)
        log = run/(stage+'.log')
        with log.open('w') as output:
            result = subprocess.run([sys.executable, '-u', *command], cwd=ROOT, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        processes.append(dict(stage=stage, exit_code=result.returncode))
        write(run/'processes.json', processes)
        print('FINISH', stage, result.returncode, flush=True)
        if result.returncode:
            print('\n'.join(log.read_text().splitlines()[-60:]), flush=True)
            raise RuntimeError(stage+' failed, see '+str(log))

    invoke('local', [str(ROOT/'fc_out_bias_epilogue/probe.py'), str(run)])
    local = read(run/'local.json')
    if local['status'] != 'LOCAL_PASS':
        write(run/'report.json', dict(decision=local['status'], stage='local', loads=[],
                                      full_candidate_tokens='NOT_RUN', end_to_end='NOT_RUN'))
        return
    batches = local['eligible_batches']
    write(run/'dispatch.json', dict(batches=batches, scheme='bias-epilogue', source='local.json'))
    env['FC_OUT_BIAS_BATCHES'] = ','.join(map(str, batches))
    reference_runtime = reference_env = None

    def full(stage, entry, mode):
        nonlocal reference_runtime, reference_env
        invoke(stage, [str(ROOT/'fc_out_bias_epilogue/worker.py'), '--out', str(run/stage),
                       '--entry', entry, '--mode', mode])
        raw = stage_check(run/stage, mode, 'candidate', cases)
        runtime, environment = read(run/stage/'runtime.json'), read(run/stage/'environment-after.json')
        extension = read(run/stage/'native-extension.json')
        if extension['sha256'] != read(run/'runtime.json')['native_sha256']:
            raise ValueError('Local and full-model native extension identities differ')
        if entry == 'candidate' and runtime['metadata']['fc_out_bias_batches'] != batches:
            raise ValueError('Unexpected candidate batch dispatch')
        if reference_runtime is None:
            reference_runtime, reference_env = runtime, environment
            if any(runtime[k] != read(run/'runtime.json')[k] for k in ('assets', 'tokenizer_sha256')):
                raise ValueError('Local and full-model assets differ')
        for key in ('assets', 'tokenizer_sha256', 'model_source_sha256', 'native'):
            if runtime[key] != reference_runtime[key]:
                raise ValueError('Runtime changed across workers: '+key)
        for key in ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries'):
            if environment[key] != reference_env[key] or environment[key] != read(run/'environment-after.json')[key]:
                raise ValueError('Environment changed across workers: '+key)
        return raw

    full('tokens-A', 'control', 'tokens')
    full('tokens-B', 'candidate', 'tokens')
    a_nodes = read(run/'tokens-A/graph-nodes.json')
    b_nodes = read(run/'tokens-B/graph-nodes.json')
    a_paths = read(run/'tokens-A/capture-paths.json')
    b_paths = read(run/'tokens-B/capture-paths.json')
    if a_paths != b_paths or len(a_nodes) != len(b_nodes) or len(a_nodes) != len(a_paths):
        raise ValueError('Different or incomplete full-step capture paths')
    for path, a, b in zip(a_paths, a_nodes, b_nodes):
        row = next(r for r in local['rows'] if r['batch'] == path['batch'])
        for kind in (0, 1, 2):
            local_delta = row['graph']['A']['node_types'].count(kind)-row['graph']['B']['node_types'].count(kind)
            if local_delta % 3:
                raise ValueError('Local bias region has an inconsistent per-step node delta')
            expected = local_delta//3 if path['batch'] in batches else 0
            if a['node_types'].count(kind)-b['node_types'].count(kind) != expected:
                raise ValueError('Full-step bias fusion does not match the local graph')
    raws = {}
    for stages, label in [(POLICY['screen'], 'screen'), (POLICY['confirmation'], 'confirmation')]:
        for stage in stages:
            raws[stage] = full(stage, 'control' if stage.startswith('A') else 'candidate', 'bench')
        report = summarize(raws, stages, batches)
        report.update(stage=label, batches=batches, full_tokens='EXACT_4608', graph='PASS',
                      decision=(('PERFORMANCE_CANDIDATE' if label == 'confirmation' else 'POSITIVE_SCREEN')
                                if report['positive'] else 'NO_GAIN'), formal_abba='NOT_RUN', official_score='NOT_MEASURED')
        write(run/(label+'.json'), report)
        write(run/'report.json', report)
        print('DECISION', report['decision'], flush=True)
        if not report['positive']:
            return


def main():
    run = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive = run.with_suffix('.tar')
    code = 1
    try:
        experiment(run)
        code = 0
    except BaseException:
        failure = traceback.format_exc()
        (run/'failure.txt').write_text(failure)
        write(run/'report.json', dict(decision='INCONCLUSIVE', error=failure))
        traceback.print_exc()
    finally:
        write(run/'compiled-artifacts.json', {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in run.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in ('.so', '.hsaco')})
        (run/'exit-code.txt').write_text(str(code)+'\n')
        set_run_permissions(run)
        with tarfile.open(archive, 'w', dereference=False) as tar:
            tar.add(run, arcname=run.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY', run, flush=True)
        print('EVIDENCE_TAR', archive, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
