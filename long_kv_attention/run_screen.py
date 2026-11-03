"""Frozen token gate then one mirrored complete-generation screen on exclusive BW."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = '60357ffb03bb47741bb5932b8409eb7796d2fd81'
LOCAL_KERNEL_SHA256 = '4571fa33f56e63178fcd2551681c24bd5305c46238b74c29e1b4e4e94ca095d3'
POLICY = {'base': BASE, 'order': ['A1', 'B1', 'B2', 'A2'], 'warmup': 3, 'repeat': 5,
          'rule': 'load 3 reduction >=5%; load 1/2/4 regressions <1%; sum of four means decreases; all gates pass',
          'profiler': False, 'automatic_retry': False, 'automatic_merge': False}


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def write(path, data): path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
def git(*args): return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def stage_check(folder, mode, entry, cases):
    captures = read(folder/'capture-paths.json')
    expected_shapes = {(1,288), (8,288), (4,544), (4,576)}
    if not expected_shapes.issubset({(x['batch'], x['capacity']) for x in captures}):
        raise ValueError('Missing public-shape graph capture evidence')
    for row in captures:
        route = 'cap288' if row['capacity'] == 288 else ('long' if entry == 'candidate' and row['batch'] == 4 and row['capacity'] in (544, 576) else 'math')
        if row['expected'] != route or row[route] != 108 or any(row[k] for k in ('cap288', 'long', 'math') if k != route):
            raise ValueError('Capture route mismatch')
    if mode == 'tokens':
        rows = read(folder/'outputs.json')
        if len(rows) != 4 or sum(x['comparison']['same'] for x in rows) != 4608:
            raise ValueError('NUMERICAL_FAILURE: full Token reference gate')
        if any(x['load'] != case['id'] or x['outputs'] != case['reference_outputs'] for x, case in zip(rows, cases)):
            raise ValueError('NUMERICAL_FAILURE: public reference mismatch')
        if len(read(folder/'lifecycle.json')) != 5:
            raise ValueError('Incomplete lifecycle')
        return rows
    files = list((folder/'raw').glob('*/result.json'))
    if len(files) != 1: raise ValueError('Expected one benchmark result')
    raw = read(files[0])
    if raw['status'] != 'completed' or len(raw['loads']) != 4 or raw['warmup_per_load'] != 3 or raw['repeat_per_load'] != 5:
        raise ValueError('Incomplete benchmark')
    records = read(folder/'outputs.json')
    for case, row in zip(cases, raw['loads']):
        if row['load_id'] != case['id'] or len(row['runs']) != 5:
            raise ValueError('Benchmark load mismatch')
        if any(not r['exact_match'] or r['same'] != r['total'] for r in row['runs']):
            raise ValueError('NUMERICAL_FAILURE: measured token mismatch')
        if any(not math.isfinite(r['time_s']) or r['time_s'] <= 0 for r in row['runs']):
            raise ValueError('Invalid benchmark time')
        group = [r for r in records if r['load'] == case['id'] and r['phase'] in ('warmup','measured')]
        if len(group) != 8: raise ValueError('Missing request diagnostics')
        anchor = group[2]['diagnostics']
        if any(any(r['diagnostics'][k] != anchor[k] for k in ('capture_count','kv_pointers')) for r in group[3:]):
            raise ValueError('Measured graph recapture or KV reallocation')
    compilation = read(folder/'compile-observations.json')
    # Each load validates its reference, 3 warmups and 5 measured calls.
    if len(compilation) != 36:
        raise ValueError('Missing compiler observations')
    for i in range(4):
        group = compilation[i*9:(i+1)*9]
        if any(row != group[3] for row in group[4:]):
            raise ValueError('Inductor or Triton compilation during measured generation')
    measured = [x for x in raw['compile_recording']['calls'] if x['phase'] == 'measured']
    if not raw['compile_recording']['available'] or len(measured) != 20 or any(x['new_backend_invocations'] != 0 for x in measured):
        raise ValueError('Compilation during measured generation')
    return raw


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    head = git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Tracked workspace changes')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head], cwd=ROOT, check=True)
    controls = ['attention_cap288', 'joined_inductor_dataflow_tail', 'joined_gemm_inductor', 'tools/bench_joined_gemm_inductor.py', 'graph_dataflow_compiled_tail','graph_dataflow_fusion','compiled_decode_tail',
                'cross_module_gemm','full_step_graph','mlp_native','mlp_block_dispatch',
                'progen2/models','public_test.py','tools/benchmark_inference.py']
    subprocess.run(['git','diff','--quiet',BASE,head,'--',*controls], cwd=ROOT, check=True)
    sources = ['long_kv_attention/solution.py', 'long_kv_attention/kernel.py', 'attention_cap288/solution.py', 'attention_cap288/kernel.py',
               'joined_inductor_dataflow_tail/solution.py', 'joined_gemm_inductor/solution.py',
               'graph_dataflow_compiled_tail/solution.py', 'graph_dataflow_fusion/solution.py',
               'graph_dataflow_fusion/kernel.py', 'compiled_decode_tail/probe.py',
               'cross_module_gemm/solution.py', 'cross_module_gemm/core.py', 'full_step_graph/solution.py']
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    if hashes['long_kv_attention/kernel.py'] != LOCAL_KERNEL_SHA256:
        raise ValueError('Kernel differs from the local DCU gate')
    write(out/'identity.json', {'head': head, 'base': BASE, 'branch': git('branch', '--show-current'),
                                'source_sha256': hashes,
                                'local_gate': '20261103T050844Z-exp-long-kv-attention-myd_7gxv'})
    write(out/'policy.json', POLICY)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = read(out/'cases.json')['loads']
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', PYTHONHASHSEED='20261101')
    processes = []
    reference_runtime = reference_environment = reference_extension = None
    for stage in ('tokens-A','tokens-C',*POLICY['order']):
        if git('rev-parse','HEAD') != head or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Tracked source changed during screen')
        mode = 'tokens' if stage.startswith('tokens-') else 'bench'
        entry = 'control' if stage in ('tokens-A','A1','A2') else 'candidate'
        cmd = [sys.executable, '-u', str(ROOT/'long_kv_attention/worker.py'),
               '--out', str(out/stage), '--entry', entry, '--mode', mode]
        print('START', stage, flush=True)
        with (out/(stage+'.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append({'stage': stage, 'exit_code': result.returncode})
        write(out/'processes.json', processes)
        print('FINISH', stage, result.returncode, flush=True)
        if result.returncode:
            fail = out/stage/'failure.json'
            message = read(fail)['error'] if fail.exists() else 'worker failed'
            raise ValueError(message + ': ' + stage)
        stage_check(out/stage, mode, entry, cases)
        runtime = read(out/stage/'runtime.json')
        extension = read(out/stage/'native-extension.json')
        environment = read(out/stage/'environment-before.json')
        if reference_runtime is None:
            reference_runtime, reference_environment, reference_extension = runtime, environment, extension
        else:
            if extension['sha256'] != reference_extension['sha256']:
                raise ValueError('Native extension differs between stages')
            if any(runtime[k] != reference_runtime[k] for k in ('assets', 'tokenizer_sha256', 'model_source_sha256', 'native')):
                raise ValueError('Model or native runtime differs between stages')
            if any(environment[k] != reference_environment[k] for k in ('torch', 'hip', 'arch', 'precision', 'tunable', 'loaded_libraries')):
                raise ValueError('Device environment differs between stages')
        if stage == 'tokens-C':
            a, b = (read(out/name/'outputs.json') for name in ('tokens-A','tokens-C'))
            if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
                raise ValueError('NUMERICAL_FAILURE: control/candidate token mismatch')
            a, b = (read(out/name/'lifecycle.json') for name in ('tokens-A','tokens-C'))
            if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
                raise ValueError('NUMERICAL_FAILURE: lifecycle mismatch')
    raws = {stage: stage_check(out/stage, 'bench', 'control' if stage[0]=='A' else 'candidate', cases)
            for stage in POLICY['order']}
    rows = []
    for i, case in enumerate(cases):
        samples = {stage: [r['time_s'] for r in raws[stage]['loads'][i]['runs']] for stage in POLICY['order']}
        a = statistics.mean(samples['A1']+samples['A2'])
        b = statistics.mean(samples['B1']+samples['B2'])
        rows.append({'load': case['id'], 'control_mean_s': a, 'candidate_mean_s': b,
                     'reduction_pct': 100*(1-b/a), 'samples_s': samples})
    total_a = sum(r['control_mean_s'] for r in rows)
    total_b = sum(r['candidate_mean_s'] for r in rows)
    positive = (rows[2]['reduction_pct'] >= 5 and
                all(rows[i]['reduction_pct'] > -1 for i in (0, 1, 3)) and total_b < total_a)
    write(out/'report.json', {'decision': 'POSITIVE_CANDIDATE' if positive else 'NO_GAIN',
          'loads': rows, 'control_total_s': total_a, 'candidate_total_s': total_b,
          'total_reduction_pct': 100*(1-total_b/total_a), 'policy': POLICY})
    print('DECISION', 'POSITIVE_CANDIDATE' if positive else 'NO_GAIN', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Output directory already exists; choose a new path')
    try:
        run(args.out.resolve())
    except Exception as exc:
        if args.out.exists():
            write(args.out/'failure.json', {'decision': 'NUMERICAL_FAILURE' if 'NUMERICAL_FAILURE' in str(exc) else 'BLOCKED',
                  'error': str(exc), 'traceback': traceback.format_exc()})
        traceback.print_exc()
        sys.exit(1)
