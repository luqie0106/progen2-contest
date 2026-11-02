#!/usr/bin/env python3
"""Four-load independent-process A1/B1/B2/A2 using the original Benchmark."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics as S
import subprocess
import sys
import traceback

from mlp_native_common import ROOT, sha, write
from cross_module_gemm_worker import identity, same_environment, same_model

GATE1_SHA = '99daa1357713346a8b5fbb55ca4c537bb49ba998'
ORDER = ('A1', 'B1', 'B2', 'A2')
CONFIG = dict(order=list(ORDER), warmup=3, repeat=5, loads='all-four-public',
              minimum_reduction_percent=1.0,
              rule='Every load: aggregate reduction >=1%, both mirrored B/A means faster, max(all B)<min(all A)',
              retries=False, profiler=False, merge=False)


def read(folder, name):
    return json.loads((folder/name).read_text())


def prerequisite(gate1):
    from review_cross_module_gemm import review
    report = review(gate1)
    previous = report['identity']
    if report['decision'] != 'GO_FOR_ABBA' or previous['commit'] != GATE1_SHA:
        raise ValueError('Require the accepted Gate 1 session')
    current = identity()
    # Only this experiment's observers/launcher/tests may evolve; all original
    # model, control, candidate, numerical policy and timing sources must match.
    allowed = {'tools/cross_module_gemm_worker.py', 'tools/check_cross_module_gemm.py'}
    for path, digest in previous['sources'].items():
        if path not in allowed and current['sources'].get(path) != digest:
            raise ValueError('Gate 1 runtime/protocol source changed: '+path)
    return dict(accepted_sha=GATE1_SHA, execution_sha=current['commit'],
                reused_local_checks=486, reused_full_token_loads=4)


def premerge_prerequisite(formal, integration_sha):
    report = review(formal)
    previous = read(formal, 'identity.json')
    if report['decision'] != 'FORMAL_ABBA_PASS' or previous['commit'] != 'a086147c3fbaff58743f362681fda9aa2600d336':
        raise ValueError('Require the accepted complete formal ABBA before premerge validation')
    current = identity()
    allowed = {'tools/cross_module_gemm_worker.py', 'tools/cross_module_gemm_abba.py',
               'tools/check_cross_module_gemm.py'}
    for path, digest in previous['sources'].items():
        if path not in allowed and current['sources'].get(path) != digest:
            raise ValueError('Premerge runtime differs from accepted formal candidate: '+path)
    def git(*args):
        return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
    if git('rev-parse','origin/integration/fp32-optimized') != integration_sha:
        raise ValueError('Latest fetched integration differs from declared premerge target')
    git('merge-base','--is-ancestor',integration_sha,'HEAD')
    git('merge-base','--is-ancestor',previous['commit'],'HEAD')
    merges = git('rev-list','--merges',integration_sha+'..HEAD').splitlines()
    matches = [commit for commit in merges
               if git('show','-s','--format=%P',commit).split() == [integration_sha,previous['commit']]]
    if len(matches) != 1:
        raise ValueError('Expected one true integration/candidate two-parent merge')
    return dict(integration_sha=integration_sha, formal_sha=previous['commit'],
                merge_sha=matches[0], execution_sha=current['commit'],
                runtime_identical_to_formal=True, entry='cross_module_gemm/solution.py',
                formal_reductions=[dict(load=r['load'],reduction_percent=r['reduction_percent'])
                                   for r in report['loads']])


def summarize(times):
    rows = []
    if len(times) != 4:
        raise ValueError('Need all four public loads')
    for load, legs in times.items():
        if set(legs) != set(ORDER) or any(len(v)!=5 for v in legs.values()):
            raise ValueError('Incomplete ABBA samples')
        if any(not math.isfinite(t) or t<=0 for v in legs.values() for t in v):
            raise ValueError('Invalid timing')
        a, b = legs['A1']+legs['A2'], legs['B1']+legs['B2']
        reduction = 100*(1-S.mean(b)/S.mean(a))
        mirrored = [S.mean(legs['B'+i]) < S.mean(legs['A'+i]) for i in ('1','2')]
        passed = reduction>=CONFIG['minimum_reduction_percent'] and all(mirrored) and max(b)<min(a)
        rows.append(dict(load=load, raw_seconds=legs, A_mean_s=S.mean(a), B_mean_s=S.mean(b),
                         reduction_percent=reduction, mirrored_positive=mirrored,
                         samples_separated=max(b)<min(a), passed=passed))
    return dict(decision='FORMAL_ABBA_PASS' if all(r['passed'] for r in rows) else 'NO_GO',
                loads=rows, all_four_loads_pass=all(r['passed'] for r in rows),
                rule=CONFIG['rule'], integration_validation='NOT_RUN', merge='NOT_DONE')


def review(out):
    if read(out,'config.json') != CONFIG:
        raise ValueError('Frozen formal policy differs')
    current = read(out,'identity.json')
    if current != read(out,'identity-after.json'):
        raise ValueError('Source identity changed during ABBA')
    processes = read(out,'processes.json')
    if [p['stage'] for p in processes] != list(ORDER) or any(p.get('exit_code')!=0 for p in processes):
        raise ValueError('Incomplete, failed or reordered process sequence')
    cases = read(ROOT/'public_test_data','public_cases.json')['loads']
    times = {c['id']:{} for c in cases}
    from full_step_graph_common import check_progress
    for stage in ORDER:
        folder = out/stage
        if read(folder,'identity.json') != current:
            raise ValueError('Worker source identity differs')
        status = read(folder,'status.json')
        if not status.get('passed') or status['mode']!='abba' or status['side']!=stage[0]:
            raise ValueError('Worker did not complete formal mode')
        if stage != 'A1':
            same_environment(out/'A1', read(folder,'environment.json'))
            same_model(out/'A1',folder)
        paths = list((folder/'benchmark').glob('*/result.json'))
        if len(paths)!=1:
            raise ValueError('Require exactly this worker Benchmark result')
        raw = json.loads(paths[0].read_text())
        if (raw['status']!='completed' or raw['git_commit']!=current['commit']
                or raw['warmup_per_load']!=3 or raw['repeat_per_load']!=5
                or [r['load_id'] for r in raw['loads']]!=list(times)):
            raise ValueError('Wrong Benchmark identity/policy/workloads')
        expected_entry = 'full_step_graph' if stage[0]=='A' else 'cross_module_gemm'
        if Path(raw['submission']).name != expected_entry:
            raise ValueError('Wrong executed entry')
        diagnostics = read(folder,'diagnostics.json')
        captures = [r for r in diagnostics if r['kind']=='capture']
        requests = [r for r in diagnostics if r['kind']=='request']
        if len(captures)!=4 or len(requests)!=32:
            raise ValueError('Incomplete Graph/request evidence')
        if stage[0]=='B' and any(r['calls']!=dict(joined=108,tail=108,old_qkv=0,old_mlp=0) for r in captures):
            raise ValueError('Joined candidate capture path not observed')
        for case, row in zip(cases, raw['loads']):
            observed = [r for r in requests if r['load']==case['id']]
            if [r['phase'] for r in observed] != ['warmup']*3+['measured']*5:
                raise ValueError('Wrong request phases')
            anchor = observed[2]['diagnostics']
            for request in observed:
                d = request['diagnostics']
                check_progress(d,'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])
                if request['phase']=='measured':
                    if request['outputs']!=case['reference_outputs']:
                        raise ValueError('TOKEN_FAILURE: '+case['id'])
                    for key in ('capture_count','kv_pointers','graph_object_id'):
                        if d[key]!=anchor[key]:
                            raise ValueError('Measured recapture or storage reallocation')
            if len(row['runs'])!=5 or any(not r['exact_match'] or r['same']!=r['total'] for r in row['runs']):
                raise ValueError('TOKEN_FAILURE or incomplete samples')
            times[case['id']][stage] = [r['time_s'] for r in row['runs']]
    result = summarize(times)
    if current.get('branch') == 'exp/cross-module-gemm-premerge':
        proof = read(out,'premerge.json')
        if proof['execution_sha'] != current['commit'] or not proof['runtime_identical_to_formal']:
            raise ValueError('Premerge prerequisite identity differs')
        result['premerge'] = proof
        result['integration_validation'] = 'PASS' if result['decision']=='FORMAL_ABBA_PASS' else 'FAILED'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate1',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expect-sha')
    p.add_argument('--formal-prerequisite',type=Path)
    p.add_argument('--integration-sha')
    p.add_argument('--exclusive-window',action='store_true')
    p.add_argument('--review-only',action='store_true')
    args = p.parse_args(); out=args.out.resolve()
    if args.review_only:
        report=review(out);print(json.dumps(report,indent=2));return 0 if report['decision']=='FORMAL_ABBA_PASS' else 1
    if not args.gate1 or not args.expect_sha or not args.exclusive_window:
        p.error('Execution requires --gate1, --expect-sha and --exclusive-window')
    out.mkdir(parents=True,exist_ok=False)
    processes=[];write(out/'processes.json',processes);write(out/'config.json',CONFIG)
    try:
        before=identity();write(out/'identity.json',before)
        if before['commit']!=args.expect_sha:
            raise ValueError('Execution SHA differs')
        write(out/'prerequisite.json',prerequisite(args.gate1.resolve()))
        if before['branch']=='exp/cross-module-gemm-premerge':
            if not args.formal_prerequisite or not args.integration_sha:
                raise ValueError('Premerge requires --formal-prerequisite and --integration-sha')
            write(out/'premerge.json',premerge_prerequisite(args.formal_prerequisite.resolve(),args.integration_sha))
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1')
        for stage in ORDER:
            if identity()!=before:
                raise ValueError('Source changed before '+stage)
            command=[sys.executable,'-u',str(ROOT/'tools/cross_module_gemm_worker.py'),
                     '--mode','abba','--side',stage[0],'--gate',str(args.gate1.resolve()/'local'),
                     '--tokens',str(args.gate1.resolve()/'tokens'),'--out',str(out/stage),'--exclusive-window']
            item=dict(stage=stage,argv=command,started_utc=datetime.now(timezone.utc).isoformat())
            processes.append(item);write(out/'processes.json',processes)
            with (out/(stage+'.processes.txt')).open('x') as stream:
                subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'],stdout=stream,check=True)
            print('START',stage,'log='+str(out/(stage+'.log')),flush=True)
            with (out/(stage+'.log')).open('x') as log:
                done=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            item.update(exit_code=done.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
            write(out/'processes.json',processes)
            print('FINISH',stage,'exit='+str(done.returncode),flush=True)
            if done.returncode:
                raise ValueError('Worker failed; no retry: '+stage)
            if identity()!=before:
                raise ValueError('Source changed after '+stage)
        write(out/'identity-after.json',identity())
        report=review(out)
    except BaseException as exc:
        report=dict(decision='BLOCKED',error=str(exc),traceback=traceback.format_exc(),merge='NOT_DONE')
        traceback.print_exc()
    write(out/'report.json',report)
    print('EXACT_SESSION='+str(out),flush=True);print(report['decision'],flush=True)
    return 0 if report['decision']=='FORMAL_ABBA_PASS' else 1


if __name__=='__main__':
    sys.exit(main())
