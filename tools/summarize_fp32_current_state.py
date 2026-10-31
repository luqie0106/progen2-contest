#!/usr/bin/env python3
"""Recompute ABBA statistics and trace/module evidence from one explicit session."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import statistics as st
from qkv_combination_status import validate_workspace_status
from run_fp32_current_state import EXTRAS

LOADS = ['load1_b1_l32_g256', 'load2_b8_l32_g256', 'load3_b4_l32_g512', 'load4_b4_l512_g64']
PIN = '11e27f85bf3e64202c0e3772bf19571eae762a28'


def validate_benchmark_status(status, branch, expected_workspace):
    lines = status.splitlines()
    if not lines or lines[0].split("...")[0] != "## " + branch:
        raise ValueError("Unexpected benchmark branch status")
    workspace = "\n".join(lines[1:])
    if workspace != expected_workspace:
        raise ValueError("Benchmark workspace differs from acquisition manifest")
    validate_workspace_status("\n".join(line for line in workspace.splitlines()
        if not (line.startswith("?? ") and line[3:] in EXTRAS)))


def read(path):
    return json.loads(path.read_text())


def one(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f'Expected one file, got {paths}')
    return paths[0]


def quantile(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p
    return xs[math.floor(i)] * (1 - i % 1) + xs[math.ceil(i)] * (i % 1)


def stats(xs):
    return dict(n=len(xs), mean=st.mean(xs), median=st.median(xs),
                stdev=st.stdev(xs), cv=st.stdev(xs) / st.mean(xs))


def paired_ci(pairs, seed=20261031):
    # Each pair is an entire independent process block across all four loads.
    # Two blocks are too few for a useful process-cluster confidence interval.
    rng = random.Random(seed)
    values = []
    for _ in range(10000):
        selected = [rng.choice(pairs) for _ in pairs]
        values.append(100 * (1 - sum(b for a, b in selected) / sum(a for a, b in selected)))
    return dict(percentiles=[quantile(values, .025), quantile(values, .975)],
                resampling_unit='paired process block', blocks=len(pairs), draws=10000,
                seed=seed, interpretation='Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference')


def union(intervals, left, right):
    merged = []
    for a, b in sorted((max(left,a), min(right,b)) for a,b in intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a,b])
    gaps, cursor = [], left
    for a,b in merged:
        if a > cursor:
            gaps.append([cursor,a])
        cursor = b
    if cursor < right:
        gaps.append([cursor,right])
    return sum(b-a for a,b in merged), gaps


def trace_metrics(trace):
    events = [e for e in trace['traceEvents'] if e.get('ph') == 'X' and 'dur' in e and 'ts' in e]
    root = one(e for e in events if e.get('cat') == 'user_annotation' and e.get('name') == 'contest_generate')
    left, right = root['ts'], root['ts'] + root['dur']
    devices = [e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')
               and e['ts'] < right and e['ts'] + e['dur'] > left]
    ids = {e.get('args', {}).get('device') for e in devices}
    if len(ids) != 1 or None in ids or not any(e['cat'] == 'kernel' for e in devices):
        raise ValueError('Requires captured kernels on one explicitly identified device')
    # Exact identifiable duplicate activities only; names never determine ownership.
    unique, seen, duplicates = [], set(), 0
    for e in devices:
        a = e.get('args', {})
        key = (e['cat'], a.get('device'), a.get('stream'), a.get('correlation'), e['ts'], e['dur'], e['name'])
        identified = all(a.get(k) is not None for k in ('device','stream','correlation'))
        if identified and key in seen:
            duplicates += 1
            continue
        if identified:
            seen.add(key)
        unique.append(e)
    devices = unique
    busy, gaps = union([(e['ts'],e['ts']+e['dur']) for e in devices], left,right)
    kernel_busy, _ = union([(e['ts'],e['ts']+e['dur']) for e in devices if e['cat']=='kernel'], left,right)
    runtime = [e for e in events if e.get('cat') in ('cuda_runtime','hip_runtime')
               and e.get('pid') == root['pid'] and left <= e['ts'] and e['ts']+e['dur'] <= right+.01]
    runtime_union, _ = union([(e['ts'],e['ts']+e['dur']) for e in runtime],left,right)
    durations = [b-a for a,b in gaps]
    return dict(window_start_us=left, window_end_us=right, window_us=right-left,
                any_device_busy_us=busy, device_idle_us=right-left-busy,
                device_busy_fraction=busy/(right-left), kernel_busy_us=kernel_busy,
                activity_counts=dict(Counter(e['cat'] for e in devices)),
                exact_duplicates_removed=duplicates, host_runtime_api_count=len(runtime),
                host_runtime_api_counts=dict(Counter(e['name'] for e in runtime)),
                host_runtime_union_us=runtime_union,
                idle_gap_count=len(gaps), idle_gap_median_us=quantile(durations,.5),
                idle_gap_p90_us=quantile(durations,.9), idle_gap_p99_us=quantile(durations,.99),
                largest_idle_gaps=[dict(start_us=a,end_us=b,duration_us=b-a) for a,b in sorted(gaps,key=lambda x:x[1]-x[0],reverse=True)[:20]],
                decode_bubble_status='Unknown: no explicit prefill/decode boundaries in this profiler; gaps cannot be called decode bubbles',
                scope='contest_generate including logging/sync; captured timeline occupancy, not physical device utilization')


def aggregate(rows, key):
    groups = {}
    for row in rows:
        group = key(row)
        dest = groups.setdefault(group, dict(group=group, rows=0, calls=0,
                    cpu_self_us=0., dcu_self_us=None, cpu_total_us=0., dcu_total_us=None,
                    attribution_status=set(), missing_dcu_rows=0))
        dest['rows'] += 1
        dest['calls'] += int(row['calls'])
        dest['attribution_status'].add(row['attribution_status'])
        if not row['dcu_self_us']:
            dest['missing_dcu_rows'] += 1
        for field in ('cpu_self_us','dcu_self_us','cpu_total_us','dcu_total_us'):
            if row[field] != '':
                dest[field] = (dest[field] or 0) + float(row[field])
    for dest in groups.values():
        dest['attribution_status'] = sorted(dest['attribution_status'])
        dest['cpu_self_us_per_generation_step'] = dest['cpu_self_us']/8
        dest['dcu_self_us_per_generation_step'] = None if dest['dcu_self_us'] is None else dest['dcu_self_us']/8
    return sorted(groups.values(), key=lambda d: d['dcu_self_us'] or 0, reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path)
    p.add_argument('--output-dir', type=Path, help='Write derived files separately from original evidence')
    args = p.parse_args()
    run = args.session.resolve()
    output = (args.output_dir or run).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = read(run/'manifest.json')
    if manifest['status'] != 'completed' or manifest['git_commit'] != PIN:
        raise ValueError('Acquisition incomplete or wrong runtime commit; no performance conclusion')
    processes = {x['name']:x for x in manifest['processes']}
    all_rows, phase, envs = [], {}, []
    for stage in ('A1','B1','B2','A2'):
        raw = one((run/stage/'raw').glob('*/result.json'))
        data = read(raw)
        runtime = read(run/stage/'runtime.json')
        if processes[stage]['exit_code'] or data['status'] != 'completed' or data['git_commit'] != PIN or data['git_branch'] != manifest['git_branch']:
            raise ValueError('Failed stage or runtime identity drift')
        validate_benchmark_status(data['git_status'], manifest['git_branch'], manifest['git_status_short'])
        if data['warmup_per_load'] != 3 or data['repeat_per_load'] != 5:
            raise ValueError('Wrong benchmark parameters')
        expected = 'baseline' if stage[0]=='A' else 'qkv_fp32_optimized'
        if Path(data['submission']).name != expected or runtime['entry'] != expected:
            raise ValueError('Wrong submission')
        if data['solution_metadata'] != runtime['metadata']:
            raise ValueError('Runtime metadata mismatch')
        envs.append((data['torch'],data['hip'],data['device']))
        captured = read(run/stage/'outputs.json')
        if len(captured) != 20 or any(c['differences'] or c['same'] != c['total'] for c in captured):
            raise ValueError('Missing output capture or token mismatch')
        phase[stage] = {}
        if [x['load_id'] for x in data['loads']] != LOADS:
            raise ValueError('Incorrect workload set/order')
        for load in data['loads']:
            lid = load['load_id']
            if len(load['runs']) != 5:
                raise ValueError('Incomplete repeats')
            phase[stage][lid] = []
            for row in load['runs']:
                if row['same'] != row['total']:
                    raise ValueError('Token mismatch; no performance conclusion')
                saved = one(c for c in captured if c['load']==lid and c['run']==row['iteration'])
                if any(saved[k] != row[k] for k in ('time_s','same','total')):
                    raise ValueError('Captured output and benchmark differ')
                if not math.isfinite(row['time_s']) or row['time_s'] <= 0:
                    raise ValueError('Invalid timing')
                phase[stage][lid].append(row['time_s'])
                all_rows.append(dict(stage=stage,load=lid,**row))
    if len(set(envs)) != 1:
        raise ValueError('Environment differs across stages')
    summary = dict(session=str(run), identity=manifest, environment=envs[0], loads={}, profiles={})
    for lid in LOADS:
        a = phase['A1'][lid]+phase['A2'][lid]
        b = phase['B1'][lid]+phase['B2'][lid]
        pairs = [(st.mean(phase[x][lid]),st.mean(phase[y][lid])) for x,y in [('A1','B1'),('A2','B2')]]
        summary['loads'][lid] = dict(A_times=a,B_times=b,A=stats(a),B=stats(b),
            relative_time_change_pct=100*(sum(b)/sum(a)-1),
            stage_means={s:st.mean(phase[s][lid]) for s in phase},
            A_process_drift_pct=100*(st.mean(phase['A2'][lid])/st.mean(phase['A1'][lid])-1),
            B_process_drift_pct=100*(st.mean(phase['B2'][lid])/st.mean(phase['B1'][lid])-1),
            process_pair_B_minus_A_s=[b-a for a,b in pairs],
            ordinal_pair_B_minus_A_s=[y-x for x,y in zip(a,b)],
            ordinal_pair_note='Same repeat index only; not ten independent process pairs',
            same=sum(r['same'] for r in all_rows if r['load']==lid),
            total=sum(r['total'] for r in all_rows if r['load']==lid),
            descriptive_cluster_bootstrap_decrease_pct=paired_ci(pairs))
    a_total = sum(sum(phase[s][l]) for s in ('A1','A2') for l in LOADS)
    b_total = sum(sum(phase[s][l]) for s in ('B1','B2') for l in LOADS)
    process_pairs = [(sum(st.mean(phase[a][l]) for l in LOADS),sum(st.mean(phase[b][l]) for l in LOADS))
                     for a,b in [('A1','B1'),('A2','B2')]]
    summary['overall'] = dict(A_all_40_runs_s=a_total,B_all_40_runs_s=b_total,
        A_sum_four_workload_means_s=a_total/10,B_sum_four_workload_means_s=b_total/10,
        relative_time_change_pct=100*(b_total/a_total-1),
        process_pair_B_minus_A_s=[b-a for a,b in process_pairs],
        descriptive_cluster_bootstrap_decrease_pct=paired_ci(process_pairs))
    for label in ('profile-B1','profile-B8'):
        if processes[label]['exit_code'] or processes[label+'-accounting']['exit_code']:
            raise ValueError('Profile/accounting failed')
        raw = one((run/label/'raw').glob('*/metadata.json'))
        data = read(raw)
        if data['status'] != 'completed' or data['git_commit'] != PIN or data['git_branch'] != manifest['git_branch']:
            raise ValueError('Incomplete or wrong profile')
        if (data['torch'],data['hip'],data['device']) != envs[0]:
            raise ValueError('Profile environment differs')
        if data['solution_metadata'] != read(run/label/'runtime.json')['metadata']:
            raise ValueError('Profile runtime metadata differs')
        options=data['options']
        if options['activities'] != 'cpu+cuda' or not all(options[k] for k in ('module_scopes','module_report','trace','measure_unprofiled')):
            raise ValueError('Required profile evidence was not requested')
        validate_benchmark_status(data['git_status'].strip(), manifest['git_branch'], manifest['git_status_short'])
        row = one(data['loads'])
        if row['profile_new_tokens'] != 8 or row['same'] != row['total'] or row['unprofiled_consistency']['same'] != row['unprofiled_consistency']['total']:
            raise ValueError('Profile token count or precision failed')
        lid = row['id']
        with (raw.parent/(lid+'.modules.csv')).open() as f:
            modules = list(csv.DictReader(f))
        with (raw.parent/(lid+'.module_ops.csv')).open() as f:
            ops = list(csv.DictReader(f))
        types = {m['module_path']:m['module_type'] for m in modules}
        # Role is the actual module path suffix; no semantic kernel-name attribution.
        roles = aggregate(modules,lambda r: r['module_type']+' / '+r['module_path'].rsplit('.',1)[-1])
        direct = aggregate(ops,lambda r: types[r['module_path']]+' / '+r['operator_name'])
        detail = dict(metadata=data, category_self=aggregate(modules,lambda r:r['module_type']),
            actual_path_roles=roles,direct_operators=direct,
            timeline=trace_metrics(read(raw.parent/(lid+'.trace.json'))),
            normalization='All /token values divide by 8 generation steps (prefill included), not batch*8 output positions',
            attention_chain='QK/AV retained as aten::bmm if no reliable independent scopes; mul/add/cat/copy_ not relabeled RoPE')
        summary['profiles'][label] = detail
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'measurements.csv').open('w') as f:
        fields=['stage','load','iteration','time_s','same','total']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n'); w.writeheader(); w.writerows(all_rows)
    lines=['# 当前 FP32 integration 实测汇总', '', f'本轮目录：`{run}`',
           f'运行身份：`{manifest["git_branch"]}@{PIN}`；Torch/HIP/device：`{envs[0]}`。',
           '完整命令、工作区、模型文件 SHA256、源码 SHA256 和进程日志见 manifest.json / */command.json / */runtime.json。', '',
           '## 四负载 Benchmark', '', '|负载|A mean|B mean|耗时变化|same/total|','|---|---:|---:|---:|---:|']
    for lid,r in summary['loads'].items():
        lines.append(f'|{lid}|{r["A"]["mean"]:.6f}|{r["B"]["mean"]:.6f}|{r["relative_time_change_pct"]:.3f}%|{r["same"]}/{r["total"]}|')
    lines += ['', '变化为 B/A−1，负值代表耗时下降。四负载均值和及全部40次总耗时：', '',
              '```json',json.dumps(summary['overall'],indent=2),'```', '',
              '## 逐次结果与离散程度','']
    for lid,r in summary['loads'].items():
        lines += [f'### {lid}', '', '```json',json.dumps(r,indent=2),'```','']
    lines += ['Bootstrap 以完整进程配对为抽样单位，只有两个 AB 配对。保留描述性95%区间，但样本不足以支持稳定的统计推断；不能把进程内五次重复当作五个独立环境实验。', '',
              '## B1 / B8 短窗口画像','',
              '包含 prefill；设备 Self 为累计活动时长，busy 为区间并集。模块 Total 嵌套，类别、角色、Direct 三视图不可相加。partial 的已知时长标 *；缺失不补零。']
    for label,profile in summary['profiles'].items():
        row=profile['metadata']['loads'][0]
        lines += ['',f'### {label}', '',f'无 Profiler timing：{row["unprofiled_wall_time_s"]:.6f}s；带采集：{row["profiled_wall_time_s"]:.6f}s。',
                  '每 token 按8个生成步骤归一，包含 prefill；B8 也不除以64。', '',
                  '```json',json.dumps(dict(timeline=profile['timeline'], module_report=row.get('module_report'),
                                            kernel_launch_api_count=row.get('kernel_launch_api_count')),indent=2),'```', '',
                  '|实际模块类型|CPU Self us/step|DCU Self us/step|','|---|---:|---:|']
        for m in profile['category_self']:
            d=m['dcu_self_us_per_generation_step']
            mark='*' if any('partial' in x for x in m['attribution_status']) else ''
            lines.append(f'|{m["group"]}|{m["cpu_self_us_per_generation_step"]:.3f}|{("n/a" if d is None else f"{d:.3f}"+mark)}|')
        lines += ['', '实际路径角色排序及 Direct 算子排序（保留原生名称）：', '', '```json',
                  json.dumps(dict(roles=profile['actual_path_roles'],direct=profile['direct_operators']),indent=2),'```']
    lines += ['', '## 下一项实验审核与旧结论边界', '',
        'Confirmed：上表仅描述本次捕获活动与完整 Benchmark 样本。Accounting pass 只证明捕获数据守恒。',
        'Inferred：由热点大小提出候选，不把热点时长直接等同可回收收益。需结合 B1/B8 角色和 Direct 排名人工完成 P0/P1 决策。',
        'Unknown：没有当前前驱配置的同环境配对 Trace，不能量化 grouped QKV 的占比下降幅度；没有独立边界不能拆分 QK/AV 或宣称 decode bubble 根因。', '',
        '|候选|本轮处理|证据要求|','|---|---|---|',
        '|Attention 链融合/布局|P1，待角色/Direct 排名审核后才可升 P0|bmm、scale/mask、softmax、布局活动份额及空隙重合；不靠名称猜 kernel 归属|',
        '|Attention 输出线性|P1，按实际 out_proj 路径核对|若成为热点，只走真实输入原生候选筛选 → 低开销接入 → 模型 ABBA|',
        '|MLP/GEMM/activation|P1，待类别/角色排名审核|比较 MLP Self 与 fc_in/act/fc_out，不能把父子 Total 累加|',
        '|Host launch/Python/ATen|P1，需要因果验证|API计数/并集与设备 idle 不能单独证明可回收瓶颈|',
        '|固定 solution 8880 + Python 逐模块 Tunable|Stop|既有路线失败，不恢复|',
        '|直接合并 FP16/BF16|Hold|独立 low-precision-review 的 full-batch cross-generation boundary tracing 尚未完成|', '',
        '旧分支提升百分比不得相加；旧 integration 总收益、旧 QKV/输出线性占比、旧 MLP 排序、旧 launch 相对占比与布局残留结论均不能直接沿用。',
        '旧 profile 仅供历史对照，不能视为 11e27f8 的当前画像。未执行任何下一项优化。', '',
        '本文件为自动复算材料；在人工阅读本轮原始日志与 Trace 并给出最终瓶颈排序前，不构成完成的最终报告。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print('SUMMARY=' + str(output/'summary.json'))
    print('REPORT=' + str(output/'report.md'))


if __name__ == '__main__':
    main()
