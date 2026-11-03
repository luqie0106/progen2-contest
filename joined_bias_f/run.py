"""One frozen F experiment. Local failure stops before full-model work."""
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

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
POLICY = dict(base=BASE, local_batches=[1, 4, 8], layers=27, decode_steps=3,
              local_samples=20, local_rule='Every batch F median < A; exact outputs; graph 162 to 81',
              screen=['A0', 'F0'], confirmation=['A1', 'F1', 'F2', 'A2'], warmup=3, repeat=5,
              generation_rule='Every load mean lower, four-load sum lower; confirmation also requires both mirrored pairs lower for every load',
              profiler=False, automatic_retry=False, integration_merge=False)


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def summarize(raws, stages):
    rows = []
    for index in range(4):
        samples = {stage: [r['time_s'] for r in raws[stage]['loads'][index]['runs']] for stage in stages}
        a = statistics.mean([x for stage in stages if stage.startswith('A') for x in samples[stage]])
        f = statistics.mean([x for stage in stages if stage.startswith('F') for x in samples[stage]])
        rows.append(dict(load=raws[stages[0]]['loads'][index]['load_id'], control_s=a, candidate_s=f,
                         reduction_pct=100*(1-f/a), samples_s=samples,
                         equal_weight_speedup_pct=100*(a/f-1)))
    total_a = sum(row['control_s'] for row in rows)
    total_f = sum(row['candidate_s'] for row in rows)
    positive = all(row['candidate_s'] < row['control_s'] for row in rows) and total_f < total_a
    if stages == POLICY['confirmation']:
        positive = positive and all(statistics.mean(row['samples_s']['F'+pair]) <
                                    statistics.mean(row['samples_s']['A'+pair])
                                    for row in rows for pair in ('1', '2'))
    return dict(positive=positive, loads=rows, control_total_s=total_a, candidate_total_s=total_f,
                total_reduction_pct=100*(1-total_f/total_a),
                equal_weight_mean_speedup_pct=statistics.mean(row['equal_weight_speedup_pct'] for row in rows))


def experiment(run):
    head = git('rev-parse', 'HEAD')
    controls = ['submission', 'long_kv_attention', 'attention_cap288', 'joined_inductor_dataflow_tail',
                'joined_gemm_inductor', 'graph_dataflow_compiled_tail', 'graph_dataflow_fusion',
                'compiled_decode_tail', 'cross_module_gemm', 'full_step_graph', 'mlp_native',
                'mlp_block_dispatch', 'progen2/models', 'public_test.py', 'tools/benchmark_inference.py']
    identity = dict(head=head, base=BASE, branch=git('branch', '--show-current'),
                    status=git('status', '--porcelain'),
                    sources={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                             for p in git('ls-files', 'joined_bias_f', 'persistent_decode', *controls).splitlines()
                             if (ROOT/p).is_file() and (ROOT/p).suffix in ('.py', '.cpp')})
    write(run/'identity.json', identity)
    write(run/'policy.json', POLICY)
    if identity['branch'] != 'exp/joined-bias-f-27layer' or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Expected clean dedicated F experiment branch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    subprocess.run(['git', 'diff', '--quiet', BASE, head, '--', *controls], cwd=ROOT, check=True)
    (run/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(run/'cases.json')['loads']
    env = dict(os.environ, JOINED_BIAS_RUN=str(run), PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261103')
    for key, leaf in [('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                      ('TORCH_EXTENSIONS_DIR', 'extensions')]:
        env[key] = str(run/leaf)
    processes = []

    def invoke(stage, command):
        print('START', stage, flush=True)
        with (run/(stage+'.log')).open('w') as log:
            process = subprocess.run([sys.executable, '-u', *command], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        processes.append(dict(stage=stage, exit_code=process.returncode))
        write(run/'processes.json', processes)
        print('FINISH', stage, process.returncode, flush=True)
        if process.returncode:
            raise RuntimeError(f'{stage} failed, inspect {run/(stage+".log")}')

    invoke('local', [str(ROOT/'joined_bias_f/probe.py'), str(run)])
    local = read(run/'local.json')
    if local['status'] != 'LOCAL_PASS':
        write(run/'report.json', dict(decision=local['status'], stage='local', loads=[],
                                      full_tokens='NOT_RUN', end_to_end='NOT_RUN'))
        return
    reference_runtime = reference_environment = None

    def full(stage, entry, mode):
        nonlocal reference_runtime, reference_environment
        invoke(stage, [str(ROOT/'joined_bias_f/worker.py'), '--out', str(run/stage),
                       '--entry', entry, '--mode', mode])
        # Both arms already contain integrated capacity-288 AND long-KV attention.
        raw = stage_check(run/stage, mode, 'candidate', cases)
        runtime = read(run/stage/'runtime.json')
        environment = read(run/stage/'environment-after.json')
        if reference_runtime is None:
            reference_runtime, reference_environment = runtime, environment
            if any(environment[key] != read(run/'environment-after.json')[key]
                   for key in ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries')):
                raise ValueError('Local and full-model runtime environments differ')
            if any(runtime[key] != read(run/'runtime.json')[key]
                   for key in ('assets', 'tokenizer_sha256', 'model_source_sha256')):
                raise ValueError('Local and full-model assets or model source differ')
            if runtime['native']['sha256'] != read(run/'runtime.json')['native_sha256']:
                raise ValueError('Local and full-model native binaries differ')
        else:
            for key in ('assets', 'tokenizer_sha256', 'model_source_sha256', 'native'):
                if runtime[key] != reference_runtime[key]:
                    raise ValueError('Runtime differs across workers: '+key)
            for key in ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries'):
                if environment[key] != reference_environment[key]:
                    raise ValueError('Environment differs across workers: '+key)
        nodes = read(run/stage/'graph-nodes.json')
        paths = read(run/stage/'capture-paths.json')
        if len(nodes) != len(paths) or any(n['child_graphs'] for n in nodes):
            raise ValueError('Incomplete full-model graph-node evidence')
        return raw

    full('tokens-A', 'control', 'tokens')
    full('tokens-F', 'candidate', 'tokens')
    control_nodes = read(run/'tokens-A/graph-nodes.json')
    fused_nodes = read(run/'tokens-F/graph-nodes.json')
    control_paths = read(run/'tokens-A/capture-paths.json')
    fused_paths = read(run/'tokens-F/capture-paths.json')
    if control_paths != fused_paths or len(control_nodes) != len(fused_nodes):
        raise ValueError('Different full-model capture paths')
    if any(a['kernels']-f['kernels'] != 27 or f['memcpy'] > a['memcpy']
           for a, f in zip(control_nodes, fused_nodes)):
        raise ValueError('Expected 27 fewer full-step kernels and no additional memcpy nodes')
    raws = {}
    for stages, label in [(POLICY['screen'], 'screen'), (POLICY['confirmation'], 'confirmation')]:
        for stage in stages:
            raws[stage] = full(stage, 'control' if stage.startswith('A') else 'candidate', 'bench')
        report = summarize(raws, stages)
        report.update(stage=label, full_tokens='EXACT_4608', graph='PASS',
                      decision=('PERFORMANCE_CANDIDATE' if label == 'confirmation' else 'POSITIVE_SCREEN')
                               if report['positive'] else 'NO_GAIN',
                      official_score='NOT_MEASURED', formal_abba='NOT_RUN')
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
        (run/'failure.txt').write_text(traceback.format_exc())
        write(run/'report.json', dict(decision='INCONCLUSIVE', error=traceback.format_exc()))
        traceback.print_exc()
    finally:
        write(run/'compiled-artifacts.json',
              {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in run.rglob('*') if p.is_file() and not p.is_symlink()
               and p.suffix in ('.so', '.hsaco')})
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
