#!/usr/bin/env python3
"""Recompute full-step numerical gates and per-load performance from exact evidence."""
import argparse
import json
from pathlib import Path

from full_step_graph_common import CONFIG,ENTRIES,ORDER,lifecycle,check_progress,summarize
from mlp_integration_abccba import read
from mlp_dispatch_abba_common import verify_manifest
from mlp_dispatch_tokens_common import compare_tokens,validate_cases


def exact(case,outputs):
    comparison=compare_tokens(case,outputs,case['reference_outputs'])
    if comparison['same']!=comparison['total']:raise ValueError('NUMERICAL_FAILURE: full sequence mismatch')
    return comparison['total']


def token_gate(root):
    cases=read(root,'cases.json')['loads'];validate_cases(cases)
    count=0;all_lifecycle={};all_rows={}
    for side in ENTRIES:
        folder=root/('tokens-'+side);rows=read(folder,'outputs.json');all_rows[side]=rows
        if len(rows)!=4:raise ValueError('Incomplete full-token gate')
        previous_key=None;captures=0
        for case,row in zip(cases,rows):
            if row['load']!=case['id']:raise ValueError('Token load order differs')
            count+=exact(case,row['outputs'])
            check_progress(row['diagnostics'],side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
            if side=='C':
                key=(case['batch_size'],case['prefix_tokens']+case['new_tokens'])
                captures+=key!=previous_key;previous_key=key
                if row['diagnostics']['capture_count']!=captures:raise ValueError('Capture lifecycle differs')
        requests=lifecycle(cases);extra=read(folder,'lifecycle.json');all_lifecycle[side]=extra
        if len(extra)!=len(requests):raise ValueError('Incomplete lifecycle gate')
        for request,row in zip(requests,extra):
            if row['request']!=request:raise ValueError('Lifecycle inputs differ')
            value=row['outputs']
            if len(value)!=request['batch'] or any(len(s)!=request['tokens'] for s in value):
                raise ValueError('NUMERICAL_FAILURE: lifecycle shape')
            check_progress(row['diagnostics'],side,request['batch'],request['length'],request['tokens'])
            if side=='C':
                key=(request['batch'],request['length']+request['tokens'])
                captures+=key!=previous_key;previous_key=key
                if row['diagnostics']['capture_count']!=captures:raise ValueError('Graph rebuilt on same shape or stale on new shape')
        if not(extra[0]['outputs']==extra[2]['outputs']==extra[4]['outputs']):
            raise ValueError('NUMERICAL_FAILURE: A/B/A state leak')
        if side!='A' and not(extra[0]['diagnostics']['kv_pointers']==extra[1]['diagnostics']['kv_pointers']==extra[2]['diagnostics']['kv_pointers']):
            raise ValueError('Same-shape KV pointers changed')
    for side in ('B','C'):
        for a,b in zip(all_lifecycle['A'],all_lifecycle[side]):
            if a['outputs']!=b['outputs']:raise ValueError('NUMERICAL_FAILURE: lifecycle differs from current control')
    kernel=read(root/'tokens-C','kernel-check.json')
    expected_kernel={(b,p,m) for b in (1,4,8) for p in (0,31,287,575,1023) for m in ('eager','graph')}
    observed_kernel={(r['batch'],r['position'],r['mode']) for r in kernel['cases']}
    if (kernel['status']!='PASS' or len(kernel['cases'])!=30 or observed_kernel!=expected_kernel
            or not all(r['bitwise'] for r in kernel['cases'])):
        raise ValueError('Incomplete/failed joint-RoPE adapter bit checks')
    logits=[]
    for b,c in zip(all_rows['B'],all_rows['C']):
        bb=[x for row in b['last_logits'] for x in row];cc=[x for row in c['last_logits'] for x in row]
        import math
        if len(bb)!=len(cc) or not all(math.isfinite(x) for x in bb+cc):
            raise ValueError('NUMERICAL_FAILURE: missing/nonfinite final logits')
        logits.append(dict(load=b['load'],graph_vs_static_eager_last_logits_max_abs=max(abs(x-y) for x,y in zip(bb,cc))))
    return dict(status='TOKEN_AND_LIFECYCLE_PASS',full_public_positions=count,
                kernel_adapter='BITWISE_PASS',final_logits_diagnostics=logits,
                limitation='No full-model bitwise/eager-envelope acceptance claim; no device trace collected')


def review(root,hashes=True):
    if hashes:verify_manifest(root)
    if read(root,'config.json')!=CONFIG:raise ValueError('Protocol differs')
    if read(root,'identity.json')!=read(root,'identity-after.json'):raise ValueError('Checkout changed')
    expected=['tokens-'+s for s in ENTRIES]+ORDER
    processes=read(root,'processes.json')
    if [p['stage'] for p in processes]!=expected or any(p.get('exit_code')!=0 for p in processes):
        raise ValueError('Missing/reordered/failed processes')
    gate=token_gate(root);cases=read(root,'cases.json')['loads']
    common_env=None;common_assets=None;common_native=None
    times={str(c['id']):{} for c in cases};positions=0
    for stage in expected:
        folder=root/stage;side=stage[-1] if stage.startswith('tokens-') else stage[0]
        env=read(folder,'environment-after.json');runtime=read(folder,'runtime.json')
        if common_env is None:common_env=env
        if env!=common_env:raise ValueError('Runtime environment changed: '+stage)
        asset={k:runtime[k] for k in ('assets','tokenizer_sha256','model_source_sha256','model_config')}
        if common_assets is None:common_assets=asset
        if asset!=common_assets:raise ValueError('Model/tokenizer differs')
        if common_native is None:common_native=runtime['native']
        if runtime['native']!=common_native:raise ValueError('Native library changed')
        if runtime['entry']!=ENTRIES[side] or len(runtime['plans'])!=54:raise ValueError('Runtime installation differs')
        if stage.startswith('tokens-'):continue
        records=read(folder,'outputs.json')
        if len(records)!=36:raise ValueError('Incomplete benchmark outputs')
        for case,index in zip(cases,range(0,36,9)):
            group=records[index:index+9]
            if [r['phase'] for r in group]!=['reference']+['warmup']*3+['measured']*5:
                raise ValueError('Benchmark observation phases differ')
            warm_capture=group[3].get('diagnostics',{}).get('capture_count') if side!='A' else None
            for slot,row in enumerate(group):
                if row['load']!=case['id']:raise ValueError('Wrong benchmark load')
                if row['phase']!='reference':
                    check_progress(row['diagnostics'],side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
                if slot>=4:
                    positions+=exact(case,row['outputs'])
                    if side!='A' and row['diagnostics']['capture_count']!=warm_capture:
                        raise ValueError('Graph preparation happened during measurement')
                    if side!='A' and row['diagnostics']['kv_pointers']!=group[3]['diagnostics']['kv_pointers']:
                        raise ValueError('KV reallocation happened during measurement')
        files=list((folder/'raw').glob('*/result.json'))
        if len(files)!=1:raise ValueError('Need exact raw benchmark')
        raw=json.loads(files[0].read_text())
        if raw['status']!='completed' or raw['warmup_per_load']!=3 or raw['repeat_per_load']!=5:
            raise ValueError('Incomplete benchmark')
        if [r['load_id'] for r in raw['loads']]!=list(times):raise ValueError('Wrong raw workloads')
        for case,row in zip(cases,raw['loads']):
            if len(row['runs'])!=5 or any(r['same']!=r['total'] or r['total']!=case['batch_size']*case['new_tokens'] for r in row['runs']):
                raise ValueError('NUMERICAL_FAILURE: raw benchmark consistency')
            times[row['load_id']][stage]=[r['time_s'] for r in row['runs']]
    return dict(summarize(times),token_gate=gate,measured_agreed_positions=positions,
                measurement_preparation='NO_RECAPTURE_OR_REALLOCATION_OBSERVED',
                graph_evidence='Python replay calls plus device counter/position/output progression; not a hipGraphLaunch trace')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('session',type=Path)
    args=parser.parse_args();print(json.dumps(review(args.session.resolve()),indent=2))
