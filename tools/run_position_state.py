#!/usr/bin/env python3
"""Sequential correctness gate, microbench, official ABBA; new session every run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = '8a0d526b5f7ce49a30736d05c841aee093e30c01'
BRANCH = 'feat/position-state-cache'
TOOLS = {'tools/check_position_state_cache.py', 'tools/position_state_worker.py',
         'tools/bench_position_state.py', 'tools/run_position_state.py', 'tools/check_position_state_workflow.py'}


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_identity():
    if git('branch', '--show-current') != BRANCH:
        raise ValueError('Requires ' + BRANCH)
    subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', BASE, 'HEAD'], check=True)
    if git('diff', '--name-only', 'HEAD') or git('diff', '--cached', '--name-only'):
        raise ValueError('Tracked changes must be committed before acquisition')
    changed = git('diff', '--name-only', BASE, 'HEAD').splitlines()
    if any(not (x.startswith(('position_state_cache/', 'reports/position-state-cache/')) or x in TOOLS) for x in changed):
        raise ValueError('Unexpected changes relative to the integration baseline')
    paths = [x for x in git('ls-files').splitlines() if x.endswith('.py') or x == 'public_test_data/public_cases.json']
    return dict(branch=BRANCH, commit=git('rev-parse', 'HEAD'), baseline=BASE,
                source_sha256={x:file_hash(ROOT/x) for x in paths})


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def verify_numerical_gate(session):
    cases = read(ROOT/'public_test_data/public_cases.json')['loads']
    expected = {c['id']:c for c in cases}
    results = []
    for side in ('A', 'B'):
        result = read(session/f'numerical-{side}/result.json')
        assert result['status'] == 'passed' and result['full_workloads'] == 4
        rows = result['checks']
        assert len(rows) == 4 and {r['load'] for r in rows} == set(expected)
        for row in rows:
            case = expected[row['load']]
            assert row['same'] == row['total'] == case['batch_size']*case['new_tokens']
            assert row['outputs'] == case['reference_outputs'] and not row['differences']
        results.append(rows)
    assert {r['load']:r['outputs'] for r in results[0]} == {r['load']:r['outputs'] for r in results[1]}
    a, b = (read(session/f'numerical-{side}/runtime.json') for side in ('A','B'))
    for key in ('torch', 'hip', 'device', 'model_class_sha256', 'model_config'):
        assert a[key] == b[key], ('runtime mismatch', key)


def summarize(session):
    verify_numerical_gate(session)
    manifest = read(session/'manifest.json')
    expected = {c['id'] for c in read(ROOT/'public_test_data/public_cases.json')['loads']}
    runs = {}
    for label in ('A1','B1','B2','A2'):
        paths = list((session/label/'raw').glob('*/result.json'))
        assert len(paths) == 1
        result = read(paths[0])
        assert result['status'] == 'completed'
        assert result['git_commit'] == manifest['source_identity']['commit']
        assert result['warmup_per_load'] == 3 and result['repeat_per_load'] == 5
        assert {r['load_id'] for r in result['loads']} == expected
        runs[label] = {r['load_id']:r['runs'] for r in result['loads']}
        for rows in runs[label].values():
            assert len(rows) == 5 and all(r['same'] == r['total'] and r['exact_match'] for r in rows)
        runtime = read(session/label/'runtime.json')
        numerical = read(session/('numerical-A' if label.startswith('A') else 'numerical-B')/'runtime.json')
        for key in ('torch','hip','device','model_class_sha256','model_config'):
            assert runtime[key] == numerical[key]
    loads = []
    for load in sorted(expected):
        per = {label:rows[load] for label,rows in runs.items()}
        means = {k:statistics.mean(r['time_s'] for r in rows) for k,rows in per.items()}
        a = statistics.mean([means['A1'], means['A2']])
        b = statistics.mean([means['B1'], means['B2']])
        pairs = [100*(means['B1']/means['A1']-1),100*(means['B2']/means['A2']-1)]
        loads.append(dict(load=load, runs=per, stage_means_s=means, A_mean_s=a, B_mean_s=b,
                          time_change_pct=100*(b/a-1), process_pair_change_pct=pairs,
                          both_pairs_faster=all(x<0 for x in pairs),
                          A_process_drift_pct=100*(means['A2']/means['A1']-1),
                          B_process_drift_pct=100*(means['B2']/means['B1']-1)))
    result = dict(status='completed', decision='NEED_MORE_EVIDENCE',
                  decision_note='No automatic ACCEPT from two process pairs; assess noise, environment and microbench separately', loads=loads)
    write(session/'summary.json', result)
    lines = ['# Position State Cache 本轮四负载 ABBA', '', '|负载|A mean s|B mean s|变化%|两对变化%|', '|---|---:|---:|---:|---|']
    for row in loads:
        lines.append(f"|{row['load']}|{row['A_mean_s']:.9f}|{row['B_mean_s']:.9f}|{row['time_change_pct']:.4f}|{row['process_pair_change_pct']}|")
    lines += ['', '逐次耗时、same/total、进程漂移见summary.json。只有两个进程配对，不自动认定稳定收益。']
    (session/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=ROOT/'data/position-state-cache')
    p.add_argument('--summarize', type=Path, help='Offline review of THIS explicit session; no acquisition')
    p.add_argument('--profile', action='store_true', help='Optional B1/B8 8-token original profiler and accounting')
    p.add_argument('--trace', action='store_true', help='Explicit optional trace export (requires --profile)')
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize.resolve())
        return
    if args.trace and not args.profile:
        p.error('--trace requires --profile')
    os.chdir(ROOT)
    identity = source_identity()
    status = git('status', '--short')
    args.output_root.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix='session-', dir=args.output_root.resolve()))
    print('EXACT_SESSION=' + str(session), flush=True)
    env = dict(os.environ, PROGEN_ATTENTION_BACKEND='sdpa-math', PROGEN_QKV_LAYOUT='native',
               PROGEN_MLP_VARIANT='custom-gelu', PROGEN_MLP_DTYPE='float32', PROGEN_QKV_GROUPED='1')
    weights = ROOT/'progen2/checkpoints/progen2-medium'
    assets = [ROOT/'progen2/tokenizer.json'] + sorted(x for x in weights.rglob('*') if x.is_file())
    assert (weights/'pytorch_model.bin').is_file(), 'Weights must already be installed'
    manifest = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                    source_identity=identity, git_status=status, model_sha256={str(x.relative_to(ROOT)):file_hash(x) for x in assets},
                    environment={k:v for k,v in env.items() if k.startswith(('PROGEN_','HIP_','ROCR_','CUDA_','HSA_','OMP_','MKL_','PYTORCH_'))},
                    argv=sys.argv, processes=[])
    write(session/'manifest.json', manifest)

    def execute(name, argv):
        if source_identity() != identity or git('status', '--short') != status:
            raise ValueError('Source/workspace changed; stopping')
        with (session/(name+'-processes.txt')).open('w') as f:
            subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'], stdout=f, check=True)
        row = dict(name=name, argv=argv, started_utc=datetime.now(timezone.utc).isoformat())
        manifest['processes'].append(row)
        write(session/'manifest.json', manifest)
        print('BEGIN '+name, flush=True)
        with (session/(name+'.log')).open('w') as log:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                for line in process.stdout:
                    log.write(line); log.flush(); print(line, end='', flush=True)
                code = process.wait()
            except BaseException:
                process.terminate(); process.wait()
                raise
        row.update(exit_code=code, finished_utc=datetime.now(timezone.utc).isoformat())
        write(session/'manifest.json', manifest)
        if code:
            raise RuntimeError(f'{name} failed ({code}); no subsequent tests')

    def worker(label, mode, entry, *extra):
        execute(label, [sys.executable,'-u','tools/position_state_worker.py','--mode',mode,
                        '--entry',entry,'--out',str(session/label),
                        *(['--numerical-session',str(session)] if mode != 'numerical' else []), *extra])
    try:
        execute('position-values', [sys.executable,'tools/check_position_state_cache.py','--device','cuda:0','--output',str(session/'position-values.json')])
        worker('numerical-A', 'numerical', 'qkv_fp32_optimized')
        worker('numerical-B', 'numerical', 'position_state_cache')
        verify_numerical_gate(session)
        write(session/'numerical_gate.json', dict(status='passed', source_identity=identity))
        execute('micro', [sys.executable,'tools/bench_position_state.py','--out',str(session/'micro'), '--numerical-session',str(session)])
        for label, entry in (('A1','qkv_fp32_optimized'),('B1','position_state_cache'),('B2','position_state_cache'),('A2','qkv_fp32_optimized')):
            worker(label, 'bench', entry)
        if args.profile:
            for side, entry in (('A','qkv_fp32_optimized'),('B','position_state_cache')):
                for batch, load in (('1','load1_b1_l32_g256'),('8','load2_b8_l32_g256')):
                    label = f'profile-{side}-b{batch}'
                    worker(label, 'profile', entry, '--load',load, *(['--trace'] if args.trace else []))
                    paths = list((session/label/'raw').iterdir())
                    assert len(paths) == 1
                    execute(label+'-accounting', [sys.executable,'tools/check_profile_accounting.py',str(paths[0])])
        if source_identity() != identity or git('status','--short') != status:
            raise ValueError('Final source/workspace identity changed')
        summarize(session)
        manifest['status'] = 'completed'
    except BaseException as exc:
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(session/'manifest.json', manifest)


if __name__ == '__main__':
    main()
