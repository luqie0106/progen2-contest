#!/usr/bin/env python3
"""Sequential A gate -> full-generate screen -> formal ABBA. Always archive evidence."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics as S
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from mlp_native_common import write


def samples(folder):
    paths = list((folder/'benchmark').glob('*/result.json'))
    if len(paths) != 1:
        raise ValueError('Expected one Benchmark result')
    data = json.loads(paths[0].read_text())
    if data['status'] != 'completed' or len(data['loads']) != 4:
        raise ValueError('Incomplete Benchmark')
    values = {load['load_id']: [r['time_s'] for r in load['runs']] for load in data['loads']}
    if any(not math.isfinite(t) or t <= 0 for xs in values.values() for t in xs):
        raise ValueError('Invalid raw timings')
    return values


def reuse_gate(folder):
    """Reuse unchanged computation evidence; only the two launcher files may differ."""
    from full_step_graph_common import check_progress
    read = lambda name: json.loads((folder/name).read_text())
    state = read('status.json')
    if state != dict(passed=True, mode='gate'):
        raise ValueError('Require a completed gate')
    old = read('identity.json')
    allowed = {'tools/graph_dataflow_worker.py', 'tools/run_graph_dataflow.py'}
    import hashlib
    for name, digest in old['sources'].items():
        if name not in allowed and hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Gate computation changed: '+name)
    kernel = read('kernel.json'); actual = read('actual-input.json')
    if (len(kernel) != 32 or any(r['bitwise_q_k_v'] != [True]*3 for r in kernel)
            or len(actual) != 108 or any(r != [True]*3 for r in actual)):
        raise ValueError('Incomplete or failed numerical evidence')
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    requests = read('requests.json')
    if len(requests) != 12:
        raise ValueError('Incomplete Token/lifecycle evidence')
    for i, case in enumerate(cases):
        for index in (i, 5+2*i):
            row = requests[index]
            if row['outputs'] != case['reference_outputs']:
                raise ValueError('Stored full Token mismatch')
            check_progress(row['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    return old


def main(out, reused_gate=None):
    out.mkdir(parents=True, exist_ok=False)
    status = dict(decision='FAILED', candidate='A-rope-direct-kv',
                  screen_rule='any load reduction >=2%; no load regression >=1%',
                  formal_rule='each load >=1% reduction; both mirrored pairs positive; max(B)<min(A)',
                  premerge='NOT_RUN', automatic_retry=False)
    gate_folder = reused_gate if reused_gate is not None else out/'gate'
    def run(name, mode, side='B'):
        folder = out/name
        env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
        with (out/(name+'.log')).open('w') as log:
            process = subprocess.run([sys.executable, str(ROOT/'tools/graph_dataflow_worker.py'),
                                      '--mode', mode, '--side', side, '--out', str(folder)],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(out/(name+'-exit.json'), dict(exit_code=process.returncode))
        if process.returncode:
            raise RuntimeError('Gate stopped; see '+str(out/(name+'.log')))
        if name != 'gate':
            from cross_module_gemm_worker import same_environment, same_model
            same_environment(gate_folder, json.loads((folder/'environment.json').read_text()))
            same_model(gate_folder, folder)
            current = json.loads((folder/'identity.json').read_text())
            old = json.loads((gate_folder/'identity.json').read_text())
            ignored = {'tools/graph_dataflow_worker.py', 'tools/run_graph_dataflow.py'} if reused_gate else set()
            if any(current['sources'].get(p) != digest for p, digest in old['sources'].items() if p not in ignored):
                raise ValueError('Execution source identity changed')
        return folder
    try:
        if reused_gate is None:
            run('gate', 'gate')
        else:
            old = reuse_gate(reused_gate)
            status['reused_gate'] = dict(path=str(reused_gate), execution_sha=old['commit'],
                                        current_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                                        changes='benchmark compile observer and gate reuse only; computation identical')
            write(out/'gate-reuse.json', status['reused_gate'])
        a = samples(run('screen-A', 'screen', 'A'))
        b = samples(run('screen-B', 'screen', 'B'))
        reduction = {k:100*(1-S.mean(b[k])/S.mean(a[k])) for k in a}
        status['screen_reduction_percent'] = reduction
        if max(reduction.values()) < 2 or min(reduction.values()) <= -1:
            status['decision'] = 'NO_GO_A'
            return
        legs = {name:samples(run(name,'abba',name[0])) for name in ('A1','B1','B2','A2')}
        rows = []
        for k in a:
            aa = legs['A1'][k]+legs['A2'][k]; bb = legs['B1'][k]+legs['B2'][k]
            reduction = 100*(1-S.mean(bb)/S.mean(aa))
            passed = (reduction >= 1 and max(bb)<min(aa)
                      and all(S.mean(legs['B'+n][k])<S.mean(legs['A'+n][k]) for n in ('1','2')))
            rows.append(dict(load=k, reduction_percent=reduction, passed=passed,
                             raw_seconds={n:legs[n][k] for n in legs}))
        status['formal'] = rows
        status['decision'] = 'FORMAL_ABBA_PASS' if all(r['passed'] for r in rows) else 'NO_GO_A'
    finally:
        write(out/'review.json', status)
        with tarfile.open(str(out)+'.tar.gz','w:gz') as archive:
            archive.add(out,arcname=out.name)
            if reused_gate is not None:
                archive.add(reused_gate, arcname=out.name+'/reused-gate')
        print(json.dumps(status, indent=2), flush=True)
        print('ARCHIVE='+str(out)+'.tar.gz', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                        ('graph-dataflow-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    parser.add_argument('--reuse-gate', type=Path, help='Explicit passed gate; unchanged compute sources required')
    args = parser.parse_args()
    main(args.out.resolve(), args.reuse_gate.resolve() if args.reuse_gate else None)
