#!/usr/bin/env python3
"""Review saved experiment artifacts; never runs inference."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics as st


def read(p):return json.loads(Path(p).read_text())


def one(paths):
    paths=list(paths)
    if len(paths)!=1:raise ValueError(f'Expected one artifact, got {paths}')
    return paths[0]


def launches(run):
    result={}
    for load in ('B1','B8'):
        pair={}
        for side,expected,symbol in [('A',432,'_rotary_kernel'),('B',216,'_qk_joint_rotary_kernel')]:
            folder=run/f'profile-{side}-{load}'
            metadata=read(one((folder/'raw').glob('*/metadata.json')))
            assert metadata['status']=='completed' and metadata['options']['profile_tokens']==8
            assert metadata['options']['module_scopes'] is False
            assert len(metadata['loads'])==1
            record=metadata['loads'][0]
            assert record['same']==record['total']==(8 if load=='B1'else 64)
            assert record['unprofiled_consistency']['same']==record['total']
            runtime=read(folder/'runtime.json')
            assert runtime['entry']==('qkv_fp32_optimized'if side=='A'else 'qk_joint_rope')
            assert metadata['solution_metadata']==runtime['metadata']
            path=one((folder/'raw').glob('*/*.trace.json'));raw=path.read_bytes()
            es=[e for e in json.loads(raw)['traceEvents']if e.get('ph')=='X']
            rt=defaultdict(list)
            for e in es:
                if e.get('cat')in ('cuda_runtime','hip_runtime'):
                    rt[e.get('args',{}).get('correlation')].append(e)
            dev=[e for e in es if e.get('cat')in ('kernel','gpu_memcpy','gpu_memset')]
            kernels=[e for e in dev if e['cat']=='kernel']
            target=[e for e in kernels if e['name']==symbol]
            assert len(target)==expected,(path,len(target),expected)
            ids=[e['args']['correlation']for e in target]
            assert len(set(ids))==expected
            assert all(len(rt[i])==1 and rt[i][0]['name']=='hipModuleLaunchKernel'for i in ids)
            assert not any(e['name']==('_qk_joint_rotary_kernel'if side=='A'else '_rotary_kernel')for e in kernels)
            target_ids={id(e)for e in target}
            nonrope=Counter((e['cat'],e['name'])for e in dev if id(e)not in target_ids)
            pair[side]=dict(trace=str(path),trace_sha256=hashlib.sha256(raw).hexdigest(),
                rope_kernels=len(target),rope_unique_launches=len(ids),
                rope_kernel_duration_us=sum(e['dur']for e in target),
                rope_kernel_median_us=st.median(e['dur']for e in target),
                device_activities=len(dev),kernels=len(kernels),
                nonrope_counts=sorted([dict(category=k[0],name=k[1],calls=v)for k,v in nonrope.items()],key=lambda r:(r['category'],r['name'])))
        assert pair['A']['nonrope_counts']==pair['B']['nonrope_counts'],'Extra/missing non-RoPE activity'
        assert pair['A']['kernels']-pair['B']['kernels']==216
        result[load]=pair
    return result


def benchmark(run):
    manifest=read(run/'manifest.json');records={}
    cases=read(Path(__file__).resolve().parents[1]/'public_test_data/public_cases.json')['loads']
    expected={c['id']:c for c in cases}
    for stage in ('A1','B1','B2','A2'):
        r=read(one((run/stage/'raw').glob('*/result.json')))
        assert r['status']=='completed'and r['git_commit']==manifest['git_commit']
        assert r['git_branch']==manifest['git_branch']
        assert r['warmup_per_load']==3 and r['repeat_per_load']==5 and len(r['loads'])==4
        assert {l['load_id']for l in r['loads']}==set(expected)
        runtime=read(run/stage/'runtime.json')
        assert runtime['entry']==('qk_joint_rope'if stage.startswith('B')else 'qkv_fp32_optimized')
        assert runtime['metadata']==r['solution_metadata']
        assert r['torch']==runtime['torch']and r['hip']==runtime['hip']
        for load in r['loads']:
            case=expected[load['load_id']]
            assert all(load[k]==case[k]for k in ['batch_size','prefix_tokens','new_tokens'])
            assert len(load['warmups'])==3 and len(load['runs'])==5
            for sample in load['runs']:
                assert sample['same']==sample['total']==load['batch_size']*load['new_tokens']
                assert sample['exact_match']and math.isfinite(sample['time_s'])and sample['time_s']>0
                assert sample['pid']==runtime['pid']
                elapsed=(datetime.fromisoformat(sample['finished_utc'])-datetime.fromisoformat(sample['started_utc'])).total_seconds()
                assert abs(elapsed-sample['time_s'])<.01
        generated=read(run/stage/'generated.json')
        assert len(generated)==32
        offset=0
        for case in cases:
            measured=generated[offset+3:offset+8]
            assert len(measured)==5
            assert all(x['prefixes']==case['prefixes']and x['tokens']==case['new_tokens']and x['outputs']==case['reference_outputs']for x in measured)
            offset+=8
        records[stage]=r
    environments={(r['torch'],r['hip'],r['device'])for r in records.values()}
    assert len(environments)==1,'Benchmark environments differ'
    out=[]
    for index,load in enumerate(records['A1']['loads']):
        key=load['load_id'];times={}
        for stage,r in records.items():
            x=next(l for l in r['loads']if l['load_id']==key)
            times[stage]=[s['time_s']for s in x['runs']]
        a=times['A1']+times['A2'];b=times['B1']+times['B2']
        out.append(dict(load=key,times=times,A_mean_s=st.mean(a),B_mean_s=st.mean(b),
            change_pct=100*(st.mean(b)/st.mean(a)-1),A_stdev_s=st.stdev(a),B_stdev_s=st.stdev(b),
            A_cv=st.stdev(a)/st.mean(a),B_cv=st.stdev(b)/st.mean(b),
            paired_delta_s=[st.mean(times['B1'])-st.mean(times['A1']),st.mean(times['B2'])-st.mean(times['A2'])],
            separated_samples=max(b)<min(a),same=sum(s['same']for r in records.values()for l in r['loads']if l['load_id']==key for s in l['runs']),
            total=sum(s['total']for r in records.values()for l in r['loads']if l['load_id']==key for s in l['runs'])))
    A=sum(x['A_mean_s']for x in out);B=sum(x['B_mean_s']for x in out)
    decision='NO_MEASURABLE_GAIN'if B>=A else 'PERFORMANCE_CANDIDATE'if all(x['separated_samples']and all(d<0 for d in x['paired_delta_s'])for x in out)else 'INCONCLUSIVE'
    return dict(loads=out,A_sum_means_s=A,B_sum_means_s=B,change_pct=100*(B/A-1),decision=decision,
                decision_rule='Conservative candidate requires both pairs positive and all B samples below all A samples in every load; two process pairs do not establish cross-session stability.')


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--launch-only',action='store_true')
    args=p.parse_args();result=dict(launches=launches(args.run))
    independent=read(args.run/'kernel-numeric/result.json')
    assert independent['status']=='passed'and independent['device']=='cuda:0'and independent['hip']
    assert len(independent['cases'])==64 and all(r['passed']and all(x['bitwise_equal']for x in r['comparison'])for r in independent['cases'])
    for row in independent['cases']:
        case=args.run/'kernel-numeric'/row['name']
        assert all(read(p)['passed']for p in [case/'assessment.json',case/'control-key/assessment.json',case/'control-query/assessment.json'])
    assert all(read(args.run/n/'result.json')['status']=='passed'for n in ['numeric-A','numeric-B'])
    assert read(args.run/'numeric-B/comparison.json')['all_exact']
    if not args.launch_only:
        result['benchmark']=benchmark(args.run)
        micro=read(args.run/'micro/samples.json');assert micro['status']=='completed'
        result['micro_note']=micro['scope']
        counts=Counter((r['batch'],r['sequence'],r['block'],r['variant'])for r in micro['samples'])
        assert len(counts)==16 and set(counts.values())=={25}
        assert all(r['host_enqueue_us']>0 and r['completion_wall_us']>0 and r['event_span_us']>=0 for r in micro['samples'])
        result['micro_medians']=[dict(batch=b,sequence=s,variant=v,
            **{field:st.median(r[field]for r in micro['samples']if (r['batch'],r['sequence'],r['variant'])==(b,s,v))
               for field in ['host_enqueue_us','completion_wall_us','event_span_us','process_cpu_us']})
            for b,s in [(1,32),(8,32),(1,1),(8,1)]for v in 'AB']
    (args.run/('launch-review.json'if args.launch_only else 'review.json')).write_text(json.dumps(result,indent=2)+'\n')
    if not args.launch_only:
        manifest=read(args.run/'manifest.json');bench=result['benchmark']
        lines=['# Q/K Joint RoPE DCU 实验报告','',f'判定：**{bench["decision"]}**；不自动合并。',
            f'源码提交：`{manifest["git_commit"]}`；基点：`{manifest["base"]}`。',
            f'Torch/HIP/device：{manifest["torch"]} / {manifest["hip"]} / {manifest["device"]}。','',
            '旧路径为两个独立full-head RoPE提交；新路径用同一算术函数、两个独立输出storage、一次二维grid提交。',
            '保留grouped QKV、共享展开表、Math SDPA、custom GELU；无contiguous、混合精度或Graph。',
            '历史审查及布局边界见源码 qk_joint_rope/README.md；实际Attention输入布局见numeric-*/layouts.json。','',
            '独立HIP位模式门槛64组通过；编译算术门槛和资源metadata位于kernel-numeric各案例目录。',
            '完整模型Token门槛通过；逐位置logits和首次差异见numeric-B/logits.json、first-divergence.json。','',
            '|负载|旧/新RoPE Launch|旧/新Kernel累计us|','|---|---|---|']
        for load,pair in result['launches'].items():
            lines.append(f'|{load}|{pair["A"]["rope_unique_launches"]}/{pair["B"]["rope_unique_launches"]}|{pair["A"]["rope_kernel_duration_us"]:.3f}/{pair["B"]["rope_kernel_duration_us"]:.3f}|')
        lines+=['','Kernel累计时间来自Profiler，不用来预测完整生成收益。无新增非RoPE捕获设备活动；见launch-review.json。',
                '资源metadata不是实测occupancy；仍须人工检查寄存器/溢出/共享内存与反汇编。','',
                '|四负载|A均值s|B均值s|变化%|两对B−A s|same/total|','|---|---:|---:|---:|---|---|']
        for r in bench['loads']:
            lines.append(f'|{r["load"]}|{r["A_mean_s"]:.6f}|{r["B_mean_s"]:.6f}|{r["change_pct"]:.3f}|{r["paired_delta_s"]}|{r["same"]}/{r["total"]}|')
        lines+=['',f'四负载均值和变化：{bench["change_pct"]:.3f}%。逐次时间、stdev、CV及配对方向见review.json。',
                '微基准四形状的原始ABBA样本及host/event/完成墙钟见micro/samples.json；event span含主机供给空隙。',
                '只有两对独立进程，无法建立跨会话稳定性；即使为PERFORMANCE_CANDIDATE也仅建议继续审核，不自动合并。']
        (args.run/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result.get('benchmark',{'status':'launch_gate_passed'}),indent=2))


if __name__=='__main__':main()
