#!/usr/bin/env python3
"""Audit the exact saved run and compute incremental gains against current integration."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
from qkv_combination_status import validate_workspace_status, validate_benchmark_status


def read(path):
    return json.loads(path.read_text())


def runtime(root, name, grouped):
    data = read(root/name/'runtime.json')
    assert data['entry']==('qkv_fp32_optimized' if grouped else 'attention_rope_layout')
    assert data['hip'] and data['pid']>0
    m=data['metadata']
    assert m['precision']=='fp32' and m['attention_backend']=='sdpa-math' and m['qkv_layout']=='native'
    assert m['mlp_variant']=='custom-gelu' and m['mlp_dtype']=='float32'
    assert all(m[k] for k in ('rope_cache','rope_expanded','rope_fp32_fused','rope_full_head_output','mlp_fusion_installed'))
    assert not m['compile_enabled'] and not m['kv_cache_optimization']
    assert bool(m.get('qkv_grouped',False))==grouped
    assert m.get('grouped_modules',0)==(27 if grouped else 0)
    assert m['patched_attention_modules']==m['rope_cached_modules']==m['patched_mlp_modules']==27
    assert data['observed_gelu_count']==27 and len(data['observed_attention'])==27
    assert len({x['path'] for x in data['observed_attention']})==27
    assert all(x['grouped']==grouped for x in data['observed_attention'])
    assert all(x['weight_shape']==[4608,1536] and x['weight_stride']==[1536,1]
               for x in data['observed_attention'])
    assert data['table_class']=='attention_rope_layout.core.FullHeadTables'
    return data


def smoke(root):
    import torch
    from diagnose_precision import build_reports
    a=runtime(root,'smoke-A',False); b=runtime(root,'smoke-B',True)
    assert a['pid']!=b['pid']
    for stage in ('smoke-A','smoke-B'):
        r=read(root/stage/'result.json')
        assert r['status']=='completed' and r['same']==r['total']==64
    ca=torch.load(root/'smoke-A/capture.pt',map_location='cpu',weights_only=False)
    cb=torch.load(root/'smoke-B/capture.pt',map_location='cpu',weights_only=False)
    cases=read(Path(__file__).resolve().parents[1]/'public_test_data/public_cases.json')['loads']
    load=next(x for x in cases if x['batch_size']==8)
    report,first,details=build_reports({load['id']:ca},{load['id']:cb},[load],10,True)
    (root/'smoke-report.json').write_text(json.dumps(dict(summary=report,first_divergences=first,logits=details),indent=2)+'\n')
    assert report['all_exact'] and report['loads'][0]['same']==64
    # capture() also rejects non-finite logits. No bitwise-logit requirement is invented.
    return report


def review(root):
    manifest=read(root/'manifest.json')
    assert manifest['status']=='completed' and (root/'exit-code.txt').read_text().strip()=='0'
    assert manifest['git_branch']=='exp/qkv-fp32-optimized'
    validate_workspace_status(manifest['git_status'])
    validate_workspace_status(manifest['git_status_after'])
    assert manifest['git_commit']==manifest['git_commit_after']
    assert manifest['git_status']==manifest['git_status_after']
    assert manifest['source_sha256']==manifest['source_sha256_after']
    required={'environment','identity-check','static','smoke-A','smoke-B','smoke-review','A1','B1','B2','A2',
              'processes-before','processes-after','processes-A1','processes-B1','processes-B2','processes-A2'}
    processes={p['name']:p for p in manifest['processes']}
    assert required<=processes.keys()
    for name in required:
        p=processes[name]
        assert p['exit_code']==0 and p['argv'] and p['command']
        assert (root/(name+'.stdout')).is_file() and (root/(name+'.stderr')).is_file()
        assert datetime.fromisoformat(p['started_utc'])<=datetime.fromisoformat(p['finished_utc'])
    smoke(root)
    totals={'load1_b1_l32_g256':256,'load2_b8_l32_g256':2048,
            'load3_b4_l32_g512':2048,'load4_b4_l512_g64':256}
    stages=('A1','B1','B2','A2')
    records={}; observed={}
    for stage in stages:
        observed[stage]=runtime(root,stage,stage.startswith('B'))
        files=list((root/stage/'raw').glob('*/result.json'))
        assert len(files)==1, stage
        d=read(files[0]); records[stage]=d
        assert d['status']=='completed' and d['git_commit']==manifest['git_commit']
        assert d['git_branch']==manifest['git_branch']
        validate_benchmark_status(d['git_status'],manifest['git_branch'],manifest['git_status'])
        assert d['solution_metadata']==observed[stage]['metadata']
        assert Path(d['submission']).name==observed[stage]['entry']
        assert d['warmup_per_load']==3 and d['repeat_per_load']==5 and len(d['loads'])==4
        assert {l['load_id'] for l in d['loads']}==set(totals)
        for load in d['loads']:
            assert len(load['warmups'])==3 and len(load['runs'])==5
            for r in load['runs']:
                assert r['same']==r['total']==totals[load['load_id']]
                assert r['exact_match'] and r['consistency_rate']==1
                assert math.isfinite(r['time_s']) and r['time_s']>0
                assert r['pid']==observed[stage]['pid']
                start=datetime.fromisoformat(r['started_utc']); end=datetime.fromisoformat(r['finished_utc'])
                assert abs((end-start).total_seconds()-r['time_s'])<.01
        cmd=processes[stage]['argv']
        assert cmd[cmd.index('--entry')+1]==observed[stage]['entry']
    for before,after in zip(stages,stages[1:]):
        assert datetime.fromisoformat(processes[before]['finished_utc'])<=datetime.fromisoformat(processes[after]['started_utc'])
    assert len({o['pid'] for o in observed.values()})==4
    assert len({(o['torch'],o['hip'],o['device']) for o in observed.values()})==1
    assert all(o['env']==observed['A1']['env'] for o in observed.values())
    assert all(o['observed_attention']==observed['A1' if s.startswith('A') else 'B1']['observed_attention']
               for s,o in observed.items())
    assert len({x['sdpa_code_sha256'] for o in observed.values() for x in o['observed_attention']})==1
    rows=[]; sa=sb=0
    for load in totals:
        times={s:[r['time_s'] for l in records[s]['loads'] if l['load_id']==load for r in l['runs']] for s in stages}
        means={s:statistics.mean(t) for s,t in times.items()}
        a=times['A1']+times['A2']; b=times['B1']+times['B2']
        sa+=sum(a); sb+=sum(b)
        pairs=[100*(1-means[y]/means[x]) for x,y in [('A1','B1'),('A2','B2')]]
        rows.append(dict(load_id=load,times_s=times,stage_means_s=means,
                         decrease_pct=100*(1-sum(b)/sum(a)),paired_decrease_pct=pairs,
                         A_drift_pct=100*(means['A2']/means['A1']-1),
                         B_drift_pct=100*(means['B2']/means['B1']-1),
                         A_cv=statistics.stdev(a)/statistics.mean(a), B_cv=statistics.stdev(b)/statistics.mean(b),
                         all_B_faster_than_all_A=max(b)<min(a)))
    stable=all(min(r['paired_decrease_pct'])>0 and r['all_B_faster_than_all_A'] for r in rows)
    result=dict(reference='attention_rope_layout',candidate='qkv_fp32_optimized',
                git_commit=manifest['git_commit'],loads=rows,total_A_s=sa,total_B_s=sb,
                incremental_decrease_pct=100*(1-sb/sa),matching_positions=92160,measurements=80,
                correctness_pass=True,conservative_stability_screen=stable,
                decision='eligible_for_manual_review' if stable else 'hold_no_integration',
                rule='Every workload: both AB pairs positive and max(B)<min(A). Conservative observed-sample screen, not a significance or contention proof. Inspect saved process logs and drift; never auto-merge.')
    (root/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args()
    print(json.dumps(smoke(args.run) if args.smoke_only else review(args.run),indent=2))


if __name__=='__main__':
    main()
