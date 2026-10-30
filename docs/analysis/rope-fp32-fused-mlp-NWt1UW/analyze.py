"""Read-only verification of the explicit full.NWt1UW DCU result set."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

REPO=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,default=REPO/'data/data/rope-fp32-fused-mlp/full.NWt1UW')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ROOT=args.input.resolve()
OUT=args.output.resolve()
OUT.mkdir(parents=True,exist_ok=True)
SHA='48777bcc869c3f3eaa32d29a5b560f40b61069da'
GROUPS=('A1','B1','B2','A2')
CASES=json.loads((REPO/'public_test_data/public_cases.json').read_text())['loads']
STATUS='## exp/rope-fp32-fused-mlp...origin/exp/rope-fp32-fused-mlp\n?? checkpoints'
manifest={}
def read(p):
    data=p.read_bytes();manifest[str(p.relative_to(ROOT.parent))]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    return data.decode()
def load(p):return json.loads(read(p))
def one(p,name):
    paths=list(p.glob('*/'+name));assert len(paths)==1,(p,paths)
    return paths[0]
def metadata(info,combo):
    assert info['precision']=='fp32' and info['attention_backend']=='sdpa-math' and info['qkv_layout']=='native'
    assert all(info[k] for k in ('rope_cache','rope_expanded','rope_fp32_fused'))
    assert info['patched_attention_modules']==info['rope_cached_modules']==27
    assert info['rope_fusion_options']==dict(enable_fp_fusion=False,allow_flush_denorm=False,reorder_instr=0,num_warps=4,num_stages=1)
    if combo:
        assert info['mlp_variant']=='custom-gelu' and info['mlp_dtype']=='float32'
        assert info['mlp_fusion_installed'] and info['patched_mlp_modules']==27
        assert not info['compile_enabled'] and not info['kv_cache_optimization']
def rows_check(rows,precision=False):
    assert len(rows)==4
    for row,case in zip(rows,CASES):
        assert row['load_id']==case['id']
        n=case['batch_size']*case['new_tokens']
        assert row['same']==row['total']==n and row['exact_match'] is True and row['consistency_rate']==1
        if precision:assert row['public_reference_same']==row['public_reference_total']==n
        else:
            for k in ('batch_size','prefix_tokens','new_tokens'):assert row[k]==case[k]
            assert math.isfinite(row['time_s']) and row['time_s']>0
assert read(ROOT/'commit.txt').strip()==SHA and read(ROOT/'git-status.txt').strip()==STATUS
assert read(ROOT/'merge.txt').splitlines()[:2]==[SHA,'3c483f9df190e6f3caebd625ab87e85a9e2edc93 ce2e210d163de52e4c16d902d06cef0474ddf037']
env=load(ROOT/'environment.json')
assert env['errors']=={} and env['torch']['version']=='2.4.1' and env['torch']['hip']=='6.1.25065' and env['triton']['version']=='3.0.0'
envlog=read(ROOT/'environment.log')
assert 'ENVIRONMENT_CHECK_PASSED' in envlog and '545F4D3E0072C0F422C90E221100D0EBE756989D0F09AF3EDE57736680ADB9E2' in envlog
result=dict(source=ROOT.name,git_commit=SHA,environment=dict(device='BW/gfx936',torch='2.4.1',hip='6.1.25065',triton='3.0.0',weight_sha256='545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2'))
# Recompute the compiled static gate from original IR/assembly and verify hashes.
spec=importlib.util.spec_from_file_location('artifacts',REPO/'tools/rope_fusion_artifacts.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
tensor=load(ROOT/'tensor/result.json')
assert tensor['status']=='passed' and tensor['git_commit']==SHA and tensor['git_status']==STATUS
assert tensor['device']=='cuda:0' and tensor['case_count']==41 and all(r['bitwise_equal'] and r['signed_zero_mismatches']==0 for r in tensor['cases'])
for p,h in tensor['source_sha256'].items():
    data=subprocess.check_output(['git','-C',str(REPO),'show',SHA+':'+p]);assert hashlib.sha256(data).hexdigest()==h,p
hash_count=0
for item in tensor['artifacts']:
    folder=ROOT/'tensor'/item['path'];saved=load(folder/'assessment.json');meta=load(folder/'metadata.json')
    assert saved=={k:v for k,v in item.items() if k!='path'}
    asm={}
    for filename,h in saved['files_sha256'].items():
        p=folder/filename;data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==h
        manifest[str(p.relative_to(ROOT.parent))]=dict(sha256=h,bytes=len(data));hash_count+=1
        if filename in ('kernel.llir','kernel.amdgcn'):asm[filename.split('.',1)[1]]=data.decode()
    assert module.check_artifacts(asm,meta)=={k:v for k,v in saved.items() if k!='files_sha256'}
result['tensor']=dict(cases=41,artifacts=len(tensor['artifacts']),artifact_hashes_verified=hash_count,source_hashes_verified=len(tensor['source_sha256']))
gelu=read(ROOT/'gelu-tensor.log');matches=re.findall(r'^(\d+) max_abs ([\d.e+-]+) bitwise_equal (True|False)$',gelu,re.M)
assert len(matches)==11 and all(float(e)==0 and same=='True' for _,e,same in matches)
result['gelu_tensor']=dict(cases=11,all_tested_values_equal=True,scope='saved linspace tests; not universal equivalence')
# Metadata and report consistency: full captures are recomputed separately with the original checker.
precision={}
for label,reference,candidate in [('fused_self','rope_fp32_fused','rope_fp32_fused'),('baseline','baseline','rope_fp32_fused_mlp'),('fused','rope_fp32_fused','rope_fp32_fused_mlp')]:
    folder=one(ROOT/'precision'/label,'metadata.json').parent
    m=load(folder/'metadata.json');cfg=load(folder/'config.json');summary=load(folder/'summary.json')
    assert m['status']=='completed' and m['full_workloads'] and m['git_commit']==SHA and m['git_status']==STATUS
    assert Path(cfg['reference']).name==reference and Path(cfg['candidate']).name==candidate
    rows_check(summary['loads'],True);assert summary['all_exact'] is True
    for role in ('reference','candidate'):
        meta=load(folder/(role+'_metadata.json'))
        assert meta['parameter_dtypes']==['torch.float32'] and meta['torch']=='2.4.1' and meta['hip']=='6.1.25065' and meta['device_name']=='BW'
        if role=='candidate':metadata(meta['solution_metadata'],candidate.endswith('_mlp'))
    assert load(folder/'first_divergence.json')==[]
    for capture in folder.glob('*_capture.pt'):
        data=capture.read_bytes();manifest[str(capture.relative_to(ROOT.parent))]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    details=load(folder/'topk_comparison.json');assert len(details)==4608
    assert all(r['reference']['argmax_token_id']==r['candidate']['argmax_token_id'] and r['candidate']['fp32_chosen_token_allowed_rank']==1 for r in details)
    stats=[]
    for case in CASES:
        rows=[r for r in details if r['load_id']==case['id']]
        n=case['batch_size']*case['new_tokens'];assert len(rows)==n
        stats.append(dict(load_id=case['id'],positions=n,torch_equal_vectors=sum(r['torch_equal'] for r in rows),shared_argmax_mismatches=sum(r['reference']['argmax_token_id']!=r['candidate']['argmax_token_id'] for r in rows),max_absolute_error=max(r['max_absolute_error'] for r in rows),max_relative_error=max(r['max_relative_error'] for r in rows),min_reference_margin=min(r['reference']['margin'] for r in rows)))
    precision[label]=stats
result['precision']=precision
# Paired timings, source/log crosschecks, and saved summaries.
for phase in ('development','formal'):
    records={};times={};stats={};measured=positions=0
    for group in GROUPS:
        target='rope_fp32_fused_mlp' if group.startswith('B') else 'rope_fp32_fused'
        if phase=='development':
            folder=one(ROOT/phase/group,'result.json').parent;r=load(folder/'result.json')
            assert r['status']=='completed' and r['git_commit']==SHA and r['git_status']==STATUS and r['git_branch']=='exp/rope-fp32-fused-mlp'
            assert r['purpose']=='diagnostic_benchmark_not_contest_record' and r['warmup_per_load']==3 and r['repeat_per_load']==5
            metadata(r['solution_metadata'],group.startswith('B'))
            assert r['compile_recording']['available'] is False
            assert len(r['compile_recording']['calls'])==32
            assert all(not c['available'] and c['error'] is None for c in r['compile_recording']['calls'])
            log=read(ROOT/(phase+'-'+group+'.log'))
            assert len(r['loads'])==4
            means={};groupstats=[]
            for row,case in zip(r['loads'],CASES):
                assert row['load_id']==case['id'] and len(row['runs'])==5 and len(row['warmups'])==3
                for k in ('batch_size','prefix_tokens','new_tokens'):assert row[k]==case[k]
                vals=[]
                for i,sample in enumerate(row['runs'],1):
                    assert sample['iteration']==i
                    merged=dict(row,**sample)
                    n=case['batch_size']*case['new_tokens']
                    assert sample['same']==sample['total']==n and sample['exact_match'] and sample['consistency_rate']==1
                    assert math.isfinite(sample['time_s']) and sample['time_s']>0
                    entry=f"[{case['id']}] run {i}: {sample['time_s']:.6f}s, same={n}/{n}, consistency=100.00%"
                    assert entry in log,entry
                    vals.append(sample['time_s']);measured+=1;positions+=n
                means[case['id']]=statistics.mean(vals)
                groupstats.append(dict(load_id=case['id'],runs_s=vals,mean_s=statistics.mean(vals),stdev_s=statistics.stdev(vals),min_s=min(vals),max_s=max(vals),warmup_elapsed_s=[w['elapsed_s'] for w in row['warmups']]))
            times[group]=means;stats[group]=groupstats
        else:
            folder=ROOT/phase/group;r=load(folder/'result.json');meta=read(folder/'metadata.txt').splitlines();log=read(folder/'run.log')
            assert SHA in meta and 'target='+target in meta and 'exit_code=0' in meta and 'branch=exp/rope-fp32-fused-mlp' in meta
            assert 'ENVIRONMENT_CHECK_PASSED' in log and 'PUBLIC_INTERFACE_TEST_PASSED' in log
            assert r['purpose']=='contest_test_record' and r['all_public_references_exact']
            rows_check(r['loads']);measured+=4;positions+=4608
            times[group]={row['load_id']:row['time_s'] for row in r['loads']}
            for row in r['loads']:
                assert f"[{row['load_id']}] time={row['time_s']:.4f}s, same={row['same']}/{row['total']}" in log
            if group.startswith('B'):
                line=next(l for l in log.splitlines() if l.startswith('ROPE_FP32_FUSED_MLP_METADATA='));metadata(json.loads(line.split('=',1)[1]),True)
            source=Path(read(folder/'source-run.txt').strip()).name
            original=ROOT.parent/source
            for filename in ('result.json','metadata.txt','run.log'):
                assert (folder/filename).read_bytes()==(original/filename).read_bytes()
                read(original/filename)
        assert Path(r['submission']).name==target and (r['device'],r['torch'],r['hip'])==('BW','2.4.1','6.1.25065')
        records[group]=r
    rows=[]
    saved=load(ROOT/(phase+'-summary.json'))
    for i,case in enumerate(CASES):
        key=case['id'];t={g:times[g][key] for g in GROUPS}
        p1=100*(1-t['B1']/t['A1']);p2=100*(1-t['B2']/t['A2'])
        row=dict(load_id=key,times_s=t,B1_vs_A1_reduction_pct=p1,B2_vs_A2_reduction_pct=p2,
            midpoint_reduction_pct=100*(1-(t['B1']+t['B2'])/(t['A1']+t['A2'])),
            A2_vs_A1_change_pct=100*(t['A2']/t['A1']-1),B2_vs_B1_change_pct=100*(t['B2']/t['B1']-1))
        assert saved[i]['load_id']==key
        for g in GROUPS:assert abs(saved[i]['process_means_s' if phase=='development' else 'times_s'][g]-t[g])<1e-12
        assert abs(saved[i]['B1_vs_A1_reduction_pct']-p1)<1e-12 and abs(saved[i]['B2_vs_A2_reduction_pct']-p2)<1e-12
        rows.append(row)
    multiplicity=5 if phase=='development' else 1
    totals={k:multiplicity*sum(sum(times[g].values()) for g in gs) for k,gs in [('A',('A1','A2')),('B',('B1','B2'))]}
    result[phase]=dict(measured_calls=measured,compared_positions=positions,rows=rows,process_statistics=stats,
      measured_time_sum_s=totals,descriptive_total_reduction_pct=100*(1-totals['B']/totals['A']),
      times_not_a_contest_score=True)
    if phase=='development':
        dates=[(records[g]['started_utc'],records[g]['finished_utc']) for g in GROUPS]
        assert all(dates[i][1]<dates[i+1][0] for i in range(3))
        result[phase]['process_intervals']=dict(zip(GROUPS,dates))
result['process_snapshots']={p.name:dict(contains_python_process=any(re.search(r'\bpython(?:[0-9.]*)?\b',line) for line in read(p).splitlines()[1:])) for p in sorted(ROOT.glob('*.processes.txt'))}
result['manifest']=manifest
(OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('manifest','process_snapshots','environment')},indent=2))
