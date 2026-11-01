#!/usr/bin/env python3
"""Offline full-model A/C ABBA review; no Torch or model execution."""
import argparse
from datetime import datetime
import math
from pathlib import Path

from mlp_dispatch_abba_common import CONFIG,GATE2_SESSION,TOKEN_SESSION,RUNTIME_FIELDS,read,verify_manifest,summarize
from mlp_dispatch_tokens_common import validate_cases,compare_tokens
from mlp_native_common import sha
from review_mlp_dispatch_gate2 import review as gate2_review
from run_mlp_block_dispatch import validate_checkout
from run_mlp_dispatch_tokens import verify_implementation


def review(root,verify_hashes=True):
    result=dict(decision='INCONCLUSIVE',errors=[],same=0,total=0,A_C_same=0,A_C_total=0,
                first_difference=None,ORIGINAL_GATE2='GATE2_FAILURE',REPEAT_GATE2='GATE2_PASS',
                profiler='NOT_RUN',merge='NOT_DONE')
    numerical=[]
    try:
        if verify_hashes:verify_manifest(root)
        if read(root,'config.json')!=CONFIG:raise ValueError('Preregistered ABBA config differs')
        before=read(root,'identity.json');validate_checkout(before)
        if before!=read(root,'identity-after.json'):raise ValueError('Checkout changed during ABBA')
        implementation=verify_implementation(before)
        if not implementation['matches_frozen_implementation'] or read(root,'implementation.json')!=implementation:
            raise ValueError('Frozen computation changed')
        for name in ('tools/benchmark_inference.py','tools/compile_recording.py','tools/run_storage.py','public_test.py',
                     'tools/mlp_dispatch_abba_common.py','tools/mlp_dispatch_abba_worker.py',
                     'tools/run_mlp_dispatch_abba.py','tools/review_mlp_dispatch_abba.py',
                     'tools/mlp_native_common.py','tools/mlp_dispatch_tokens_common.py'):
            if sha(Path(__file__).resolve().parents[1]/name)!=before['sources'][name]:
                raise ValueError('Benchmark helper differs from recorded source: '+name)
        cases=read(root,'cases.json')['loads'];validate_cases(cases)
        if sha(root/'cases.json')!=before['sources']['public_test_data/public_cases.json']:
            raise ValueError('Formal cases differ')
        prior=root/'gate2-prerequisite'/GATE2_SESSION
        gate=gate2_review(prior)
        if gate['verdict']!='GATE2_PASS' or read(root,'gate2-review.json')!=gate:
            raise ValueError('Missing valid accepted Gate2 prerequisite')
        manifest=read(root,'processes.json')
        if [r['stage'] for r in manifest]!=CONFIG['order'] or any(r['exit_code'] for r in manifest):
            # Preserve known numerical failures even if the next process was never run.
            for stage in CONFIG['order']:
                p=root/stage/'status.json'
                if p.exists() and read(p.parent,p.name)['status']=='NUMERICAL_FAILURE':
                    details=[]
                    saved=root/stage/'validated-outputs.json'
                    if saved.exists():
                        mapping=read(root/stage,'token-map.json')
                        for row in read(root/stage,'validated-outputs.json'):
                            if row['phase']!='measured':continue
                            case=next(c for c in cases if c['id']==row['load'])
                            ids=[[mapping[x] for x in seq] for seq in row['outputs']]
                            reference=[[mapping[x] for x in seq] for seq in case['reference_outputs']]
                            compared=compare_tokens(case,ids,reference)
                            if compared['first_difference']:details.append(dict(stage=stage,iteration=row['iteration'],**compared))
                    numerical.extend(details or [dict(stage=stage,worker_reported_status=read(p.parent,p.name))])
            raise ValueError('Four ordered fresh processes did not all complete')
        times={c['id']:{} for c in cases};outputs={};maps={};inputs={}
        prior_after=read(prior,'environment-after.json')
        for stage in CONFIG['order']:
            side=stage[0];folder=root/stage
            if read(folder,'status.json')!=dict(status='COMPLETED',side=side):raise ValueError('Worker incomplete: '+stage)
            runtime=read(folder,'runtime.json');expected=read(prior/TOKEN_SESSION,side+'/runtime.json')
            for key in (*RUNTIME_FIELDS,'entry','metadata'):
                if runtime[key]!=expected[key]:raise ValueError('Runtime differs: '+stage+'/'+key)
            if runtime['entry']!=CONFIG['entries'][side]:raise ValueError('Wrong A/C entry')
            if side=='C':
                if read(folder,'native-runtime.json')!=read(prior,'native-runtime.json'):
                    raise ValueError('Native library differs')
                if runtime['native_plans']!=[dict(layer=i,role=r,callable='LinearPlan.forward') for i in range(27) for r in ('fc_in','fc_out')]:
                    raise ValueError('Native bound-plan coverage differs')
            elif runtime['native_plans']:raise ValueError('Control unexpectedly has native plans')
            if (read(folder,'environment-before.json')!=read(prior,'environment-before.json')
                    or read(folder,'environment-after.json')!=prior_after):
                raise ValueError('Environment differs: '+stage)
            maps[stage]=read(folder,'token-map.json');inputs[stage]=read(folder,'inputs.json')
            if maps[stage]!=read(prior/TOKEN_SESSION,side+'/token-map.json'):
                raise ValueError('Token map differs')
            if inputs[stage]!=read(prior/TOKEN_SESSION,side+'/inputs.json'):
                raise ValueError('Actual encoded inputs differ')
            paths=list((folder/'raw').glob('*/result.json'))
            if len(paths)!=1:raise ValueError('Expected exactly one benchmark result per process')
            bench=read(paths[0].parent,paths[0].name)
            if (bench['status']!='completed' or bench['git_commit']!=before['head']
                    or bench['git_branch']!=before['branch'] or bench['warmup_per_load']!=3
                    or bench['repeat_per_load']!=5 or bench['solution_metadata']!=runtime['metadata']):
                raise ValueError('Benchmark status/identity/config differs')
            if (bench['torch'],bench['hip'],bench['device'])!=(prior_after['torch'],prior_after['hip'],'BW'):
                raise ValueError('Benchmark Torch/HIP/device differs')
            if Path(bench['submission']).name!=CONFIG['entries'][side]:raise ValueError('Benchmark entry differs')
            if [r['load_id'] for r in bench['loads']]!=[c['id'] for c in cases]:
                raise ValueError('Benchmark load coverage/order differs')
            validated=read(folder,'validated-outputs.json')
            if len(validated)!=36:raise ValueError('Incomplete full outputs')
            outputs[stage]={}
            for index,(case,load) in enumerate(zip(cases,bench['loads'])):
                if any(load[k]!=case[k] for k in ('batch_size','prefix_tokens','new_tokens')):
                    raise ValueError('Workload shape differs')
                if len(load['warmups'])!=3 or len(load['runs'])!=5:raise ValueError('Incomplete samples')
                records=validated[index*9:(index+1)*9];measured=[]
                for slot,row in enumerate(records):
                    phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
                    iteration=0 if slot==0 else slot if slot<=3 else slot-3
                    if (row['load'],row['phase'],row['iteration'])!=(case['id'],phase,iteration):
                        raise ValueError('Validated output order differs')
                    ids=[[maps[stage][x] for x in seq] for seq in row['outputs']]
                    if ids!=row['token_ids']:raise ValueError('Saved Token IDs differ from outputs')
                    # Length checks also cover warmup and reference records.
                    compare_tokens(case,ids,ids)
                    if phase=='reference' and row['outputs']!=case['reference_outputs']:
                        raise ValueError('Saved reference differs')
                    if phase=='measured':
                        expected_ids=[[maps[stage][x] for x in seq] for seq in case['reference_outputs']]
                        compared=compare_tokens(case,ids,expected_ids)
                        result['same']+=compared['same'];result['total']+=compared['total']
                        if compared['first_difference']:
                            numerical.append(dict(stage=stage,**compared))
                        measured.append(ids)
                outputs[stage][case['id']]=measured
                for iteration,sample in enumerate(load['runs'],1):
                    t=sample['time_s'];total=case['batch_size']*case['new_tokens']
                    if (sample['iteration']!=iteration or not math.isfinite(t) or t<=0
                            or sample['same']!=total or sample['total']!=total
                            or not sample['exact_match'] or sample['consistency_rate']!=1
                            or sample['pid']!=runtime['pid']):raise ValueError('Invalid timing/consistency sample')
                    span=(datetime.fromisoformat(sample['finished_utc'])-datetime.fromisoformat(sample['started_utc'])).total_seconds()
                    if abs(span-t)>.01:raise ValueError('Measurement timestamp differs from recorded timing')
                times[case['id']][stage]=[r['time_s'] for r in load['runs']]
        for case in cases:
            for a,c in (('A1','C1'),('A2','C2')):
                for aa,cc in zip(outputs[a][case['id']],outputs[c][case['id']]):
                    compared=compare_tokens(case,aa,cc)
                    result['A_C_same']+=compared['same'];result['A_C_total']+=compared['total']
                    if compared['first_difference']:numerical.append(dict(pair=[a,c],**compared))
        result.update(summarize(times))
        if result['total']!=92160 or result['A_C_total']!=46080:raise ValueError('Incomplete Token coverage')
    except Exception as exc:
        result['decision']='INCONCLUSIVE';result['errors'].append(type(exc).__name__+': '+str(exc))
    if numerical:
        result['decision']='NUMERICAL_FAILURE';result['numerical_failures']=numerical
        result['first_difference']=numerical[0]
    return result


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    result=review(p.parse_args().directory);print(json.dumps(result,indent=2,ensure_ascii=False))
    raise SystemExit(0 if result['decision'] in ('PERFORMANCE_CANDIDATE','NO_MEASURABLE_GAIN') else 1)
