"""B1 mirrored screen only; preserve failures, archive once, never retry."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as S
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from run_storage import create_run_dir, set_run_permissions


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def review(out):
    times, diagnostics = {}, {}
    case = next(c for c in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
                if c['batch_size'] == 1)
    for name in ('A1', 'C2a', 'C4a', 'C8a', 'C8b', 'C4b', 'C2b', 'A2'):
        folder = out/name
        data = json.loads(next((folder/'benchmark').glob('*/result.json')).read_text())
        rows = data['loads'][0]['runs']
        if data['status'] != 'completed' or len(rows) != 3 or not all(r['exact_match'] for r in rows):
            raise ValueError('Incomplete or mismatched benchmark '+name)
        if json.loads((folder/'status.json').read_text())['passed'] is not True:
            raise ValueError('Worker did not complete '+name)
        times[name] = [r['time_s'] for r in rows]
        if any(not math.isfinite(t) or t <= 0 for t in times[name]):
            raise ValueError('Invalid timing '+name)
        diagnostics[name] = json.loads((folder/'replay-timings.json').read_text())
        output = json.loads((folder/'outputs.json').read_text())
        if len(output) != 4 or any(r['outputs'] != case['reference_outputs'] for r in output[-3:]):
            raise ValueError('Raw measured Token evidence differs '+name)
        steps = case['new_tokens']-1
        k = 1 if name.startswith('A') else int(name[1])
        sizes = [k]*(steps//k) + [1]*(steps%k)
        for row in output:
            diag = row['diagnostics']
            expected = dict(counter=case['new_tokens'], position=case['prefix_tokens']+steps,
                            visible=case['prefix_tokens']+steps, replay_calls=len(sizes), all_kv_fp32=True)
            if any(diag[key] != value for key, value in expected.items()):
                raise ValueError('Raw progression differs '+name)
        if [r['steps'] for r in diagnostics[name]['replays']] != sizes:
            raise ValueError('Instrumented Replay count differs '+name)
    aa = times['A1']+times['A2']
    rows = []
    for k in (2, 4, 8):
        cc = times[f'C{k}a']+times[f'C{k}b']
        reduction = 100*(1-S.mean(cc)/S.mean(aa))
        pairs = [S.mean(times[f'C{k}{suffix}']) < S.mean(times[a])
                 for suffix, a in (('a', 'A1'), ('b', 'A2'))]
        passed = reduction >= 1 and all(pairs) and max(cc) < min(aa)
        metrics = diagnostics[f'C{k}a']
        replay = [r['device_event_ms'] for r in metrics['replays'] if r['steps'] == k]
        rows.append(dict(k=k, full_generation_mean_s=S.mean(cc),
                         full_generation_per_token_ms=S.mean(cc)*1000/case['new_tokens'],
                         reduction_percent=reduction, clear_positive=passed,
                         replay_calls=metrics['diagnostics']['replay_calls'],
                         k_replay_mean_device_ms=S.mean(replay),
                         k_replay_per_token_device_ms=S.mean(replay)/k,
                         diagnostic_host_enqueue_s=metrics['host_enqueue_total_s'],
                         diagnostic_host_schedule_loop_s=metrics['host_schedule_loop_wall_s'],
                         diagnostic_device_replays_ms=metrics['device_replay_event_total_ms']))
    promote = any(r['clear_positive'] for r in rows)
    decision = 'INCONCLUSIVE' if promote or any(r['reduction_percent'] > 0 for r in rows) else 'NO_GAIN'
    return dict(decision=decision, b1_positive=promote, b8='NOT_RUN',
                rule='B1 clear positive: >=1% reduction, both mirror pairs positive, max(C)<min(A); B8 required for PERFORMANCE_CANDIDATE',
                control_mean_s=S.mean(aa), control_diagnostics=diagnostics['A1'], raw_seconds=times, b1=rows)


def main(args):
    args.results_root.mkdir(parents=True, exist_ok=True)
    args.results_root.chmod(0o777)
    out = create_run_dir(args.results_root, ROOT)
    status = dict(decision='INCONCLUSIVE', b8='NOT_RUN', exit_code=1)
    code = 1
    try:
        def git(*a):
            return subprocess.check_output(['git', '-C', str(ROOT), *a], text=True).strip()
        write(out/'identity.json', dict(commit=git('rev-parse', 'HEAD'),
              branch=git('branch', '--show-current'), base='73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2',
              status=git('status', '--short'), sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
              for p in git('ls-files', '*.py', '*.cpp', '*.cu').splitlines()
              if p.startswith(('k_token_graph/', 'full_step_graph/', 'long_kv_attention/',
                               'attention_cap288/', 'graph_dataflow_', 'joined_', 'cross_module_gemm/',
                               'compiled_decode_tail/', 'tools/k_token', 'tools/run_k_token'))}))
        if git('branch', '--show-current') != 'exp/k-token-graph' or git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Require committed exp/k-token-graph checkout')
        for name, k in (('A1',0), ('C2a',2), ('C4a',4), ('C8a',8),
                        ('C8b',8), ('C4b',4), ('C2b',2), ('A2',0)):
            print('RUN '+name, flush=True)
            with (out/(name+'.log')).open('w') as log:
                proc = subprocess.run([sys.executable, str(ROOT/'tools/k_token_graph_worker.py'),
                                       '--k', str(k), '--out', str(out/name)],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0'))
            write(out/(name+'-exit.json'), dict(exit_code=proc.returncode))
            if proc.returncode:
                raise RuntimeError('Stopped at '+name+'; see '+str(out/(name+'.log')))
            if name != 'A1':
                from cross_module_gemm_worker import same_model
                same_model(out/'A1', out/name)
                before = json.loads((out/'A1/environment.json').read_text())
                after = json.loads((out/name/'environment.json').read_text())
                for key in ('torch', 'hip', 'arch'):
                    if before[key] != after[key]:
                        raise ValueError('Runtime identity changed: '+key)
        status = review(out)
        code = 0
    except BaseException:
        status['error'] = traceback.format_exc()
        print(status['error'], flush=True)
    finally:
        status['exit_code'] = code
        write(out/'review.json', status)
        if code == 0:
            with (out/'offline-check.log').open('w') as log:
                check = subprocess.run([sys.executable, str(ROOT/'tools/check_k_token_graph.py'),
                                        '--run', str(out)], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT)
            if check.returncode:
                code = 1
                status.update(decision='INCONCLUSIVE', exit_code=code,
                              error='Offline review failed; see offline-check.log')
                write(out/'review.json', status)
        set_run_permissions(out)
        archive_path = Path(str(out)+'.tar')
        with tarfile.open(archive_path, 'w') as archive:
            archive.add(out, arcname=out.name)
        archive_path.chmod(0o777)
        print(json.dumps(status, indent=2), flush=True)
        print('RESULT_DIR='+str(out), flush=True)
        print('ARCHIVE='+str(archive_path), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path,
                        default=Path('/public/home/xdzs2026_b0651/results/tmp'))
    sys.exit(main(parser.parse_args()))
