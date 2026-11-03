"""One four-load ABBA screen, preserving raw evidence even on failure."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions
from mlp_native_common import sha, write
from long_kv_prefill.summary import summarize

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
results = Path('/public/home/xdzs2026_b0651/results')
run = create_run_dir(results, ROOT)
archive = run.parent / (run.name + '.tar')
code = 1
try:
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', BASE, head], check=True)
    protected = ['submission', 'baseline/solution.py', 'public_test.py', 'tools/benchmark_inference.py',
                 'attention_cap288', 'long_kv_attention', 'joined_inductor_dataflow_tail',
                 'graph_dataflow_compiled_tail', 'full_step_graph', 'mlp_native', 'mlp_block_dispatch']
    subprocess.run(['git', '-C', str(ROOT), 'diff', '--quiet', BASE, head, '--', *protected], check=True)
    if subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise RuntimeError('Tracked workspace changes')
    names = ['submission/solution.py', 'long_kv_attention/solution.py', 'long_kv_attention/kernel.py',
             'attention_cap288/solution.py', 'attention_cap288/kernel.py', 'full_prefill_compile/candidate.py',
             'long_kv_prefill/solution.py', 'long_kv_prefill/worker.py', 'tools/benchmark_inference.py']
    write(run/'identity.json', {'head': head, 'integration_base': BASE, 'sources': {p: sha(ROOT/p) for p in names}})
    write(run/'policy.json', {'order': ['A1', 'C1', 'C2', 'A2'], 'warmup': 2, 'repeat': 3,
        'control': 'submission: latest long-KV integration', 'candidate': 'long_kv_prefill',
        'tokens': 'complete output equals public reference', 'profiler': False, 'automatic_retry': False,
        'decision': 'report all load means and sum; user judges after screen'})
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
    stages = {}
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
    for stage, entry in (('A1','integration'), ('C1','combined'), ('C2','combined'), ('A2','integration')):
        print('STAGE', stage, entry, flush=True)
        stage_dir = run / stage
        with (run / (stage + '.log')).open('w') as log:
            cmd = [sys.executable, '-u', str(ROOT/'long_kv_prefill/worker.py'), '--out', str(stage_dir), '--entry', entry]
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line); log.flush()
            status = process.wait()
        (run/(stage+'-exit-code.txt')).write_text(str(status)+'\n')
        if status:
            raise RuntimeError(stage + ' failed; stopping screen')
        files = list((stage_dir/'raw').glob('*/result.json'))
        if len(files) != 1:
            raise RuntimeError('Expected one raw benchmark result for ' + stage)
        stages[stage] = json.loads(files[0].read_text(encoding='utf-8'))
    fields = ('torch', 'hip', 'device', 'device_arch', 'matmul_precision', 'matmul_tf32', 'cudnn_tf32', 'tunable_enabled', 'tunable_tuning')
    runtime = {stage: json.loads((run/stage/'runtime.json').read_text(encoding='utf-8')) for stage in stages}
    if any(any(runtime[stage][field] != runtime['A1'][field] for field in fields) for stage in stages):
        raise RuntimeError('Recorded runtime configuration differs between stages')
    summary = summarize(stages, cases)
    write(run/'summary.json', summary)
    print('SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
    code = 0
except BaseException as exc:
    write(run/'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
    raise
finally:
    (run/'exit-code.txt').write_text(str(code)+'\n')
    set_run_permissions(run)
    with tarfile.open(archive, 'w', dereference=False) as tar:
        tar.add(run, arcname=run.name)
    archive.chmod(0o777)
    print('RESULT_DIRECTORY', run, flush=True)
    print('EVIDENCE_TAR', archive, flush=True)
sys.exit(code)
