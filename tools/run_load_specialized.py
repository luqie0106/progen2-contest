#!/usr/bin/env python3
"""One frozen candidate: Token/Graph -> screen -> selected ABBA -> premerge checks."""
import argparse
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
sys.path.insert(0, str(ROOT))
from mlp_native_common import write

BASE = '3321e466a48562fc950f95c0ad7b91ebb06f97cc'
CONFIG = dict(base=BASE, screen_warmup=1, screen_repeat=2, screen_threshold_percent=2.,
              regression_percent=1., formal_order=['A1', 'B1', 'B2', 'A2'],
              formal_warmup=3, formal_repeat=5,
              formal_rule='Selected loads: reduction >=2% and both mirrored pairs positive; '
                          'all loads: regression <1%. No outlier removal or retries.',
              premerge='four-load Token/Graph then four-load screen on unchanged integration',
              timing='unchanged Benchmark full generate(); no profiler', automatic_merge=False)


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def identity():
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Commit source edits before DCU execution')
    git('merge-base', '--is-ancestor', BASE, 'HEAD')
    changed = git('diff', '--name-only', BASE, 'HEAD').splitlines()
    allowed = ('load_specialized_execution/', 'docs/analysis/load-specialized-execution/',
               'tools/load_specialized_worker.py', 'tools/run_load_specialized.py',
               'tools/check_load_specialized.py', 'tools/run_load_specialized.sh')
    if any(not p.startswith(allowed) for p in changed):
        raise ValueError('Frozen integration control or unrelated sources changed')
    return dict(commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                base=BASE, control='cross_module_gemm/solution.py', changed=changed)


def benchmark(folder, repeat):
    status = read(folder/'status.json')
    if status.get('passed') is not True:
        raise ValueError('Worker failed: '+str(folder))
    raw = read(Path(status['benchmark']))
    cases = read(ROOT/'public_test_data/public_cases.json')['loads']
    if ([r['load_id'] for r in raw['loads']] != [c['id'] for c in cases]
            or raw['repeat_per_load'] != repeat or raw['status'] != 'completed'):
        raise ValueError('Incomplete four-load Benchmark')
    rows = {}
    for row in raw['loads']:
        runs = row['runs']
        if len(runs) != repeat or any(not r['exact_match'] or r['same'] != r['total'] or
                                     not math.isfinite(r['time_s']) or r['time_s'] <= 0 for r in runs):
            raise ValueError('Invalid raw samples')
        rows[row['load_id']] = [r['time_s'] for r in runs]
    return rows


def reductions(a, b):
    if a.keys() != b.keys():
        raise ValueError('Load coverage differs')
    return [dict(load=k, A_seconds=a[k], B_seconds=b[k], A_mean_s=S.mean(a[k]),
                 B_mean_s=S.mean(b[k]), reduction_percent=100*(1-S.mean(b[k])/S.mean(a[k]))) for k in a]


def select(rows):
    return ''.join('1' if r['reduction_percent'] >= 2. else '0' for r in rows)


def formal_summary(legs, mask):
    rows = reductions({k: legs['A1'][k]+legs['A2'][k] for k in legs['A1']},
                      {k: legs['B1'][k]+legs['B2'][k] for k in legs['A1']})
    for i, row in enumerate(rows):
        k = row['load']; selected = mask[i] == '1'
        mirrored = [S.mean(legs['B'+s][k]) < S.mean(legs['A'+s][k]) for s in ('1', '2')]
        row.update(selected=selected, mirrored_positive=mirrored,
                   passed=(row['reduction_percent'] > -1. and
                           (not selected or (row['reduction_percent'] >= 2. and all(mirrored)))))
    return dict(passed=any(c == '1' for c in mask) and all(r['passed'] for r in rows), loads=rows)


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    processes = []
    report = dict(decision='BLOCKED', integration_modified=False)
    write(out/'config.json', CONFIG)
    try:
        before = identity()
        if before['commit'] != args.expect_sha:
            raise ValueError('Execution SHA differs from delivered SHA')
        write(out/'identity.json', before)
        env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
                   PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1')
        anchor = out/'tokens-A'
        def leg(name, side, mode='benchmark', mask='1111', warmup=1, repeat=2, control=None):
            command = [sys.executable, '-u', str(ROOT/'tools/load_specialized_worker.py'),
                       '--mode', mode, '--side', side, '--out', str(out/name),
                       '--warmup', str(warmup), '--repeat', str(repeat)]
            if control:
                command += ['--control', str(control)]
            item = dict(stage=name, argv=command, plan_mask=mask)
            processes.append(item); write(out/'processes.json', processes)
            print('START', name, 'mask='+mask, 'log='+str(out/(name+'.log')), flush=True)
            with (out/(name+'.log')).open('x') as log:
                done = subprocess.run(command, cwd=ROOT, env=dict(env, PROGEN_LOAD_PLAN_MASK=mask),
                                      stdout=log, stderr=subprocess.STDOUT)
            item['exit_code'] = done.returncode; write(out/'processes.json', processes)
            if done.returncode:
                raise ValueError('Worker failed; no retry: '+name)
            from cross_module_gemm_worker import same_environment, same_model
            if out/name != anchor:
                same_environment(anchor, read(out/name/'environment.json'))
                same_model(anchor, out/name)
            print('PASS', name, flush=True)
            return benchmark(out/name, repeat) if mode == 'benchmark' else None

        leg('tokens-A', 'A', 'tokens')
        leg('tokens-B', 'B', 'tokens', control=anchor)
        a = leg('screen-A', 'A'); b = leg('screen-B', 'B')
        rows = reductions(a, b); mask = select(rows)
        write(out/'screen.json', dict(loads=rows, selected_mask=mask))
        print('SCREEN', json.dumps(rows), 'selected_mask='+mask, flush=True)
        report.update(screen=rows, selected_mask=mask)
        if mask == '0000':
            report.update(decision='NO_GO', reason='No load reached the >=2% screen threshold')
            return report
        if mask != '1111':
            # One deterministic rollback of rejected shapes; no new candidate search.
            leg('tokens-selected', 'B', 'tokens', mask=mask, control=anchor)
        legs = {s: leg('formal-'+s, s[0], mask=mask, warmup=3, repeat=5)
                for s in CONFIG['formal_order']}
        formal = formal_summary(legs, mask); write(out/'formal.json', formal)
        report['formal'] = formal
        if not formal['passed']:
            report.update(decision='NO_GO', reason='Formal benefit/regression gate failed; no retuning')
            return report
        # Read remote without changing the user's integration branch or worktree.
        latest = git('ls-remote', 'origin', 'refs/heads/integration/fp32-optimized').split()[0]
        write(out/'premerge-target.json', dict(expected=BASE, remote=latest))
        if latest != BASE:
            report.update(decision='BLOCKED', reason='Integration advanced; combine on isolated branch '
                          'and repeat four-load Token/Graph/screen before premerge', integration_sha=latest)
            return report
        leg('premerge-tokens', 'B', 'tokens', mask=mask, control=anchor)
        pa = leg('premerge-A', 'A', mask=mask); pb = leg('premerge-B', 'B', mask=mask)
        premerge = reductions(pa, pb)
        passed = all(r['reduction_percent'] > -1. and
                     (mask[i] == '0' or r['reduction_percent'] >= 2.) for i, r in enumerate(premerge))
        write(out/'premerge.json', dict(loads=premerge, passed=passed))
        report.update(decision='GO' if passed else 'NO_GO', premerge=premerge,
                      reason='Ready for premerge review; no automatic integration merge' if passed
                      else 'Premerge quick screen failed; no retry',
                      deployment='PROGEN_LOAD_PLAN_MASK='+mask)
        return report
    except BaseException as exc:
        report.update(decision='BLOCKED', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        return report
    finally:
        write(out/'report.json', report)
        print('DECISION='+report['decision'], 'EXACT_SESSION='+str(out), flush=True)
        # Preserve raw Benchmark samples, logs, runtime identities and partial failures.
        archive = out.with_name(out.name+'.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(out, arcname=out.name)
        print('ARCHIVE='+str(archive), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expect-sha', required=True)
    args = parser.parse_args()
    result = run(args)
    sys.exit(0 if result['decision'] in ('GO', 'NO_GO') else 1)
