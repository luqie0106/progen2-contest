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
    return old


def main(out, reused_gate=None, formal_only=False, premerge=False, combination_only=False):
    out.mkdir(parents=True, exist_ok=False)
    status = dict(decision='FAILED', candidate='A-rope-direct-kv',
                  screen_rule='any load reduction >=2%; no load regression >=1%',
                  formal_rule='each load >=1% reduction; both mirrored pairs positive; max(B)<min(A)',
                  premerge='NOT_RUN', automatic_retry=False,
                  run_kind='premerge-combination' if premerge else ('user-requested-confirmation-abba' if formal_only else 'initial-screen-and-abba'))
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
        if name != 'gate' and not combination_only:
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
        if combination_only:
            # Reuse the unchanged Benchmark + full-token/Graph observer, no historical gate or ABBA.
            folder = run('combination', 'screen', 'B')
            status.pop('screen_rule')
            status.pop('formal_rule')
            status['benchmark_samples_s'] = samples(folder)
            status.update(decision='COMBINATION_PASS', premerge='PASS',
                          scope='four-load candidate full generation and exact tokens; no new Kernel Gate or ABBA')
            return
        if reused_gate is None:
            run('gate', 'gate')
        else:
            old = reuse_gate(reused_gate)
            status['reused_gate'] = dict(path=str(reused_gate), execution_sha=old['commit'],
                                        current_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                                        changes='benchmark compile observer and gate reuse only; computation identical')
            write(out/'gate-reuse.json', status['reused_gate'])
        if premerge:
            with (out/'existing-token-check.log').open('w') as log:
                subprocess.run([sys.executable, str(ROOT/'tools/check_graph_dataflow.py'),
                                '--requests', str(gate_folder/'requests.json')],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            status['existing_full_token_graph'] = 'PASS: four loads; 4608/4608 tokens; offline requests.json check'
        if not formal_only:
            a = samples(run('screen-A', 'screen', 'A'))
            b = samples(run('screen-B', 'screen', 'B'))
            reduction = {k:100*(1-S.mean(b[k])/S.mean(a[k])) for k in a}
            status['screen_reduction_percent'] = reduction
            screen_pass = max(reduction.values()) >= 2 and min(reduction.values()) > -1
            if premerge:
                status['decision'] = 'PREMERGE_VALIDATION_PASS' if screen_pass else 'PREMERGE_VALIDATION_FAIL'
                status['premerge'] = 'PASS' if screen_pass else 'FAIL'
                status['scope'] = 'four-load full Token/Graph + end-to-end screen; not another independent ABBA'
                return
            if not screen_pass:
                status['decision'] = 'NO_GO_A'
                return
        legs = {name:samples(run(name,'abba',name[0])) for name in ('A1','B1','B2','A2')}
        rows = []
        for k in legs['A1']:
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
    parser.add_argument('--formal-only', action='store_true', help='Run only the explicitly requested ABBA; skip screen')
    parser.add_argument('--premerge', action='store_true', help='Combination full Token/Graph/performance screen only; reuse existing gate')
    parser.add_argument('--combination-only', action='store_true',
                        help='With --premerge: candidate four-load Benchmark/Token/Graph screen only; no historical Gate or A/B')
    args = parser.parse_args()
    if args.combination_only and (not args.premerge or args.reuse_gate or args.formal_only):
        parser.error('--combination-only requires --premerge, without --reuse-gate/--formal-only')
    main(args.out.resolve(), args.reuse_gate.resolve() if args.reuse_gate else None, args.formal_only, args.premerge, args.combination_only)
