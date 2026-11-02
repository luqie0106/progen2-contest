#!/usr/bin/env python3
"""One fixed candidate: local Graph GEMV -> four-load full-generation screen."""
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
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from mlp_native_common import write
from run_storage import set_run_permissions


def read(path):
    return json.loads(path.read_text())


def kernel_result(folder):
    rows = read(folder/'kernel-samples.json')
    expected = {(m, leg, sample) for m in (1, 4) for leg in ('A1','B1','B2','A2') for sample in range(5)}
    if len(rows) != 40 or {(r['M'], r['leg'], r['sample']) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate local Graph samples')
    results = []
    for m in (1, 4):
        legs = {leg:[r['us_per_projection'] for r in rows if r['M']==m and r['leg']==leg]
                for leg in ('A1','B1','B2','A2')}
        if any(not math.isfinite(t) or t <= 0 for xs in legs.values() for t in xs):
            raise ValueError('Invalid local timing')
        a, b = legs['A1']+legs['A2'], legs['B1']+legs['B2']
        reduction = 100*(1-S.mean(b)/S.mean(a))
        passed = reduction >= 2 and max(b)<min(a) and all(
            S.mean(legs['B'+i]) < S.mean(legs['A'+i]) for i in ('1','2'))
        results.append(dict(M=m, raw_us=legs, reduction_percent=reduction, passed=passed))
    return dict(passed=all(r['passed'] for r in results), loads=results,
                scope='Graph event span including bias; not pure kernel or full generation')


def benchmark_samples(folder):
    paths = list((folder/'benchmark').glob('*/result.json'))
    if len(paths) != 1:
        raise ValueError('Require this process single Benchmark output')
    raw = read(paths[0])
    cases = read(ROOT/'public_test_data/public_cases.json')['loads']
    if raw['status'] != 'completed' or [r['load_id'] for r in raw['loads']] != [c['id'] for c in cases]:
        raise ValueError('Incomplete four-load Benchmark')
    values = {}
    for load in raw['loads']:
        if len(load['runs']) != raw['repeat_per_load'] or any(
                not r['exact_match'] or r['same'] != r['total'] or not math.isfinite(r['time_s']) or r['time_s'] <= 0
                for r in load['runs']):
            raise ValueError('Invalid Token/timing evidence')
        values[load['load_id']] = [r['time_s'] for r in load['runs']]
    return values


def full_result(legs):
    formal = set(legs) == {'A1','B1','B2','A2'}
    loads = []
    for load in next(iter(legs.values())):
        if formal:
            raw = {k:v[load] for k, v in legs.items()}
            a, b = raw['A1']+raw['A2'], raw['B1']+raw['B2']
            reduction = 100*(1-S.mean(b)/S.mean(a))
            passed = reduction >= 1 and max(b)<min(a) and all(
                S.mean(raw['B'+i]) < S.mean(raw['A'+i]) for i in ('1','2'))
        else:
            raw = {k:v[load] for k, v in legs.items()}
            reduction = 100*(1-S.mean(raw['B'])/S.mean(raw['A']))
            passed = reduction > 0
        loads.append(dict(load=load, raw_seconds=raw, reduction_percent=reduction, passed=passed))
    # Freeze before DCU: full screen needs >=2% in one targeted load, ALL loads
    # nonnegative; B8 is the unchanged-kernel control and cannot be sacrificed.
    passed = (all(r['passed'] for r in loads) if formal else
              max(r['reduction_percent'] for r in loads) >= 2 and
              min(r['reduction_percent'] for r in loads) >= 0)
    return dict(decision='PERFORMANCE_CANDIDATE' if passed else 'NO_GAIN',
                formal_abba=formal, loads=loads, ready_for_abba=passed and not formal)


def archive_run(out):
    set_run_permissions(out)
    archive_path = Path(str(out)+'.tar')
    with tarfile.open(archive_path, 'w') as archive:
        archive.add(out, arcname=out.name)
    archive_path.chmod(0o777)
    print('ARCHIVE='+str(archive_path), flush=True)


def review(out):
    """Offline exact-session check; no model load or DCU inference."""
    status = read(out/'review.json')
    if status['decision'] not in ('NO_GAIN', 'PERFORMANCE_CANDIDATE'):
        return status
    b1_only = (out/'b1-reuse.json').exists()
    if b1_only:
        stages = ('A','B','A1','B1','B2','A2') if status.get('formal_abba') else ('A','B')
    elif 'reused-screen.json' in {p.name for p in out.iterdir()}:
        stages = ('A1','B1','B2','A2')
    else:
        stages = ('kernel',) if status['full_token'] != 'PASS' else ('kernel','A','B')
    for name in stages:
        if read(out/(name+'-exit.json'))['exit_code'] != 0 or not read(out/name/'status.json')['passed']:
            raise ValueError('Failed stage: '+name)
        if read(out/name/'identity.json') != read(out/'identity.json'):
            raise ValueError('Stage identity differs')
        if b1_only:
            from graph_gemm_b1_common import check_routes
            check_routes(read(out/name/'capture-routes.json'), name[0])
        from mlp_native_common import sha
        for compiled in (out/name).glob('M*-compiled.json'):
            for artifact in read(compiled)['artifacts'].values():
                if sha(out/name/artifact['path']) != artifact['sha256']:
                    raise ValueError('Compiled artifact differs')
    if 'kernel' in stages:
        from mlp_native_common import sha, compare
        rows = read(out/'kernel/numerical.json')
        cases = read(ROOT/'public_test_data/public_cases.json')['loads']
        expected = {(c['id'], offset, layer) for c in cases if c['batch_size'] != 8
                    for offset in (0,c['new_tokens']//2-1,c['new_tokens']-2) for layer in range(27)}
        if len(rows) != len(expected) or {(r['load'],r['offset'],r['layer']) for r in rows} != expected:
            raise ValueError('Incomplete actual-input coverage')
        import torch
        for row in rows:
            path = out/'kernel'/row['raw']
            if sha(path) != row['sha256']:
                raise ValueError('Changed tensor evidence')
            data = torch.load(path, map_location='cpu', weights_only=True)
            if len(data['reference']) != 2 or len(data['actual']) != 2 or not all(
                    compare(torch, r.view(torch.float32), y.view(torch.float32))['passed']
                    for r,y in zip(data['reference'],data['actual'])):
                raise ValueError('NUMERICAL_FAILURE in saved tensors')
        if kernel_result(out/'kernel') != status['kernel']:
            raise ValueError('Local timing summary differs')
    if status['full_token'] == 'PASS':
        formal = status.get('formal_abba', False)
        names = ('A1','B1','B2','A2') if formal else ('A','B')
        recomputed = full_result({name:benchmark_samples(out/name) for name in names})
        if any(status.get(k) != v for k,v in recomputed.items()):
            raise ValueError('Full-generation timing summary differs')
        cases = read(ROOT/'public_test_data/public_cases.json')['loads']
        for name in names:
            requests = read(out/name/'requests.json')
            for case in cases:
                observed = [r for r in requests if r['load'] == case['id']]
                if len(observed) != (5 if formal else 2) or any(r['outputs'] != case['reference_outputs'] for r in observed):
                    raise ValueError('Saved complete Token evidence differs')
                from full_step_graph_common import check_progress
                for request in observed:
                    check_progress(request['diagnostics'], 'C', case['batch_size'], case['prefix_tokens'], case['new_tokens'])
    return status


def main(args):
    from graph_gemm_worker import identity
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True); out.parent.chmod(0o777)
    out.mkdir(exist_ok=False)
    status = dict(decision='NOT_TESTED', full_token='NOT_TESTED', automatic_retry=False)
    try:
        current = identity(); write(out/'identity.json', current)
        if args.b1_evidence:
            from graph_gemm_b1_common import reuse_evidence
            write(out/'b1-reuse.json', reuse_evidence(args.b1_evidence))
        write(out/'command.json', dict(argv=sys.argv, native_so=str(args.native_so.resolve()),
              kernel_rule='M1 AND M4 >=2%, mirrored pairs positive, max(B)<min(A)',
              screen_rule='one load >=2%, no load regresses',
              formal_rule='each load >=1%, mirrored positive, max(B)<min(A)'))
        from mlp_native_common import sha
        assets = {'weights':ROOT/'progen2/checkpoints/progen2-medium/pytorch_model.bin',
                  'config':ROOT/'progen2/checkpoints/progen2-medium/config.json',
                  'tokenizer':ROOT/'progen2/tokenizer.json'}
        expected = {'weights':'545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2',
                    'config':'47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8',
                    'tokenizer':'e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc'}
        observed = {key:dict(path=str(path.resolve()),sha256=sha(path)) for key,path in assets.items()}
        write(out/'assets.json', observed)
        if any(observed[k]['sha256'] != expected[k] for k in expected):
            raise ValueError('Original model assets differ')
        anchor = None
        def run(name, mode, side='B'):
            nonlocal anchor
            env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
            write(out/(name+'-processes.json'), dict(snapshot=subprocess.check_output(
                ['ps','-eo','pid,ppid,stat,etime,args'], text=True)))
            with (out/(name+'.log')).open('w') as log:
                command = [sys.executable, str(ROOT/'tools/graph_gemm_worker.py'),
                    '--mode', mode, '--side', side, '--out', str(out/name),
                    '--native-so', str(args.native_so.resolve())]
                if args.b1_evidence:
                    command += ['--candidate-entry', 'graph_gemm_b1_only']
                result = subprocess.run(command, cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT)
            write(out/(name+'-exit.json'), dict(exit_code=result.returncode))
            if result.returncode:
                worker_status = read(out/name/'status.json') if (out/name/'status.json').exists() else {}
                if 'NUMERICAL_FAILURE' in worker_status.get('error', ''):
                    status['decision'] = 'NUMERICAL_FAILURE'
                raise RuntimeError('Stopped at '+name+': '+worker_status.get('error', 'see log'))
            folder = out/name
            if read(folder/'identity.json') != current:
                raise ValueError('Worker source identity differs')
            if anchor is None:
                anchor = folder
            else:
                from cross_module_gemm_worker import same_environment, same_model
                same_environment(anchor, read(folder/'environment.json')); same_model(anchor, folder)
            return folder
        if args.formal_from:
            previous = args.formal_from.resolve()
            report = review(previous)
            if report.get('decision') != 'PERFORMANCE_CANDIDATE' or not report.get('ready_for_abba'):
                raise ValueError('Formal ABBA requires a positive complete-model screen')
            if read(previous/'identity.json') != current:
                raise ValueError('Formal source differs from screened candidate')
            anchor = previous/'kernel'
            write(out/'reused-screen.json', dict(path=str(previous), identity=current))
            legs = {name:benchmark_samples(run(name, 'abba', name[0])) for name in ('A1','B1','B2','A2')}
        else:
            if not args.b1_evidence:
                folder = run('kernel', 'kernel')
                status['kernel'] = kernel_result(folder)
                if not status['kernel']['passed']:
                    status['decision'] = 'NO_GAIN'
                    return
            legs = {side:benchmark_samples(run(side, 'screen', side)) for side in ('A','B')}
        status.update(full_result(legs), full_token='PASS')
        if args.b1_evidence:
            status['screen'] = full_result(legs)
            if status['decision'] != 'PERFORMANCE_CANDIDATE':
                return
            # Same frozen policy, no repeat or variant search; positive screen
            # advances directly to the explicitly authorized formal sequence.
            status['decision'] = 'NOT_TESTED'
            legs = {name:benchmark_samples(run(name, 'abba', name[0])) for name in ('A1','B1','B2','A2')}
            status.update(full_result(legs))
    except BaseException as exc:
        status.update(error=str(exc), traceback=traceback.format_exc())
        if status['decision'] == 'PERFORMANCE_CANDIDATE':
            status['decision'] = 'NOT_TESTED'
        raise
    finally:
        write(out/'review.json', status)
        archive_run(out)
        print(json.dumps(status, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                   ('graph-gemm-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    p.add_argument('--native-so', type=Path)
    p.add_argument('--exclusive-window', action='store_true',
                   help='Operator asserts this run has an exclusive BW gfx936 window')
    p.add_argument('--formal-from', type=Path, help='Explicit positive screen; reuse its gates for formal ABBA')
    p.add_argument('--review', type=Path, help='Offline review of exactly this saved session; no inference')
    p.add_argument('--b1-evidence', type=Path,
                   help='Exact previous .tar; skip all local tests, screen B1-only then ABBA only if positive')
    args = p.parse_args()
    if args.review:
        print(json.dumps(review(args.review.resolve()), indent=2))
    else:
        if not args.native_so or not args.exclusive_window:
            p.error('Execution requires --native-so and --exclusive-window')
        if args.b1_evidence and args.formal_from:
            p.error('--b1-evidence already advances positive screen to ABBA; do not use --formal-from')
        main(args)
