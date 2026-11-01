#!/usr/bin/env python3
"""Recompute exact-session evidence, write the requested ten-part report."""
import argparse
import json
from pathlib import Path
import statistics as S
from mlp_native_common import ROOT, MS, ROLES, distribution, paired, sha, write, validate_plan_evidence

CONCLUSIONS={'NO_NATIVE_GEMM_GAIN','OPERATOR_GAIN_ONLY','MLP_GAIN_NO_MODEL_GAIN',
             'MODEL_LEVEL_GAIN','NUMERICAL_FAILURE','ENVIRONMENT_BLOCKED'}


def review(out):
    def read(name,default=None):
        path=out/name
        return json.loads(path.read_text()) if path.exists() else default
    manifest=read('manifest.json',{}); state=read('screen-state.json',{})
    operators=read('operator-results.json',[]); mlps=read('mlp-results.json',[])
    gate1=read('gate1.json',{});gate2=read('gate2.json',{})
    audit=dict(operator_comparisons=[],mlp_comparisons=[],model={},errors=[])
    identity=manifest.get('identity',{}); after=manifest.get('identity_after',{})
    for key in ('commit','git_status','sources'):
        if after.get(key)!=identity.get(key):audit['errors'].append('identity changed: '+key)
    capture=read('capture.json')
    if capture and sha(out/'real-calls.pt')!=capture['sha256']:
        audit['errors'].append('real capture checksum differs')
    for row in operators:
        for stage in ('pilot','confirmation'):
            if stage+'_raw' in row:
                recalculated=paired(row[stage+'_raw'])
                if recalculated!=row[stage]:audit['errors'].append('operator stats differ')
                audit['operator_comparisons'].append(dict(role=row['role'],M=row['M'],index=row['index'],
                                                         stage=stage,comparison=recalculated))
        if row.get('confirmation') and not row.get('correctness_passed'):
            audit['errors'].append('timed confirmation without correctness')
    if state.get('status')=='completed':
        inventory=read('candidate-inventory.json',[])
        if {(r['role'],r['M']) for r in inventory}!={(r,m) for r in ROLES for m in MS}:
            audit['errors'].append('incomplete problem inventory')
        for row in inventory:
            actual=[r['index'] for r in operators if (r['role'],r['M'])==(row['role'],row['M'])]
            if sorted(actual)!=sorted(row['candidates']):audit['errors'].append('candidate coverage differs')
        for key,indices in gate1.get('shortlist',{}).items():
            role,m=key.split(':')
            for index in indices:
                matches=[r for r in operators if r['role']==role and r['M']==int(m) and r['index']==index]
                if len(matches)!=1 or not matches[0]['confirmation']['stable_positive']:
                    audit['errors'].append('unconfirmed shortlist')
    for plan in mlps:
        for case in plan['cases']:
            if 'raw' not in case:continue
            recalculated=paired(case['raw'])
            if recalculated!=case['comparison']:audit['errors'].append('MLP stats differ')
            audit['mlp_comparisons'].append(dict(plan_id=plan['plan_id'],capture=case['capture'],comparison=recalculated))
    if gate2.get('passed'):
        try:validate_plan_evidence(out,gate2)
        except (ValueError,KeyError,FileNotFoundError) as exc:audit['errors'].append(str(exc))
        for file,digest in gate2['evidence_sha256'].items():
            if sha(out/file)!=digest:audit['errors'].append('Gate2 hash changed: '+file)
        plans=[r for r in mlps if r['passed'] and r['plan']==gate2['plan']]
        if len(plans)!=1 or len(plans[0]['cases'])!=24:
            audit['errors'].append('Gate2 lacks all 3 layers x 4 loads x 2 phases')
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    references={c['id']:c['reference_outputs'] for c in cases}
    numerical_failure=False; model_complete=True
    for phase in ('numerical-A','numerical-B','A1','B1','B2','A2'):
        outputs=read(phase+'/outputs.json',[])
        if not outputs:
            model_complete=False;continue
        expected=4 if phase.startswith('numerical') else 20
        if len(outputs)!=expected:model_complete=False
        total=same=0; first=None
        for row in outputs:
            ref=references[row['load']]
            if len(row['outputs'])!=len(ref) or any(len(a)!=len(b) for a,b in zip(row['outputs'],ref)):
                audit['errors'].append('output shape differs');continue
            differences=[dict(load=row['load'],iteration=row['iteration'],sample=i,generation_step=j,
                              actual=a,expected=b) for i,(x,y) in enumerate(zip(row['outputs'],ref))
                         for j,(a,b) in enumerate(zip(x,y)) if a!=b]
            count=sum(map(len,ref)); matched=count-len(differences)
            if (count,matched)!=(row['total'],row['same']):audit['errors'].append('Token counts differ')
            if differences:
                numerical_failure=True
                if first is None:first=differences[0]
            total+=count;same+=matched
        audit['model'][phase]=dict(same=same,total=total,first_difference=first)
        if not phase.startswith('numerical'):
            files=list((out/phase/'raw').glob('*/result.json'))
            if len(files)!=1:audit['errors'].append('Require one exact official result per phase');continue
            raw=json.loads(files[0].read_text())
            if raw['status']!='completed':model_complete=False
            if (raw['warmup_per_load'],raw['repeat_per_load'])!=(3,5):audit['errors'].append('benchmark protocol changed')
            for load in raw['loads']:
                rows=[r for r in outputs if r['load']==load['load_id']]
                if len(rows)!=len(load['runs']):audit['errors'].append('official/captured runs differ');continue
                for a,b in zip(rows,load['runs']):
                    if (a['time_s'],a['same'],a['total'])!=(b['time_s'],b['same'],b['total']):
                        audit['errors'].append('official result differs from capture')
            audit['model'][phase]['loads']=raw['loads']
    model_summary={};stable_model=False
    if model_complete and not audit['errors'] and not numerical_failure:
        totals={phase:0. for phase in ('A1','B1','B2','A2')}
        for load_id in references:
            stage={phase:[r['time_s'] for r in read(phase+'/outputs.json') if r['load']==load_id]
                   for phase in totals}
            a=stage['A1']+stage['A2'];b=stage['B1']+stage['B2']
            delta=[S.mean(stage['A1'])-S.mean(stage['B1']),S.mean(stage['A2'])-S.mean(stage['B2'])]
            for phase in totals:totals[phase]+=S.mean(stage[phase])
            model_summary[load_id]=dict(A_seconds=distribution(a),B_seconds=distribution(b),
                    paired_saving_seconds=delta,reduction_percent=(1-S.mean(b)/S.mean(a))*100,
                    both_pairs_positive=all(x>0 for x in delta))
        total_deltas=[totals['A1']-totals['B1'],totals['A2']-totals['B2']]
        # No claim of strong significance from two process pairs. Conservative
        # promotion: all loads improve in both pairs and exceed between-process
        # default drift in total, with public Tokens fully equal.
        drift=abs(totals['A1']-totals['A2'])
        stable_model=all(r['both_pairs_positive'] for r in model_summary.values()) and min(total_deltas)>drift
        audit['model_aggregate']=dict(stage_mean_sum_seconds=totals,paired_saving_seconds=total_deltas,
                  default_process_drift_seconds=drift,stable_model_trend=stable_model,
                  caveat='Only two process pairs; no strong statistical confidence claim')
    if numerical_failure:conclusion='NUMERICAL_FAILURE'
    elif audit['errors'] or state.get('status')!='completed':conclusion='ENVIRONMENT_BLOCKED'
    elif not gate1.get('passed'):conclusion='NO_NATIVE_GEMM_GAIN'
    elif not gate2.get('passed'):conclusion='OPERATOR_GAIN_ONLY'
    elif manifest.get('status')=='failed':conclusion='ENVIRONMENT_BLOCKED'
    elif not model_complete:conclusion='OPERATOR_GAIN_ONLY'
    elif stable_model:conclusion='MODEL_LEVEL_GAIN'
    else:conclusion='MLP_GAIN_NO_MODEL_GAIN'
    if conclusion=='MODEL_LEVEL_GAIN':next_action='建议合并前审核。'
    elif conclusion in ('OPERATOR_GAIN_ONLY','MLP_GAIN_NO_MODEL_GAIN') and gate2.get('passed'):
        next_action='保留一个 candidate 做更严格 ABBA。'
    elif conclusion=='ENVIRONMENT_BLOCKED':next_action='调查另一个原生 GEMM backend（先核对本轮环境失败记录）。'
    else:next_action='放弃该候选。'
    report=dict(conclusion=conclusion,identity=identity,screen_state=state,model_complete=model_complete,
                gate1=gate1,gate2_passed=gate2.get('passed',False),model_summary=model_summary,
                audit=audit,next_action=next_action)
    write(out/'review.json',report)
    explanation={
        'NO_NATIVE_GEMM_GAIN':'本轮已测试的 rocBLAS 候选没有通过独立净收益确认，不代表所有后端已最优。',
        'OPERATOR_GAIN_ONLY':'算子有通过候选；MLP或完整模型验证尚未完成晋级。',
        'MLP_GAIN_NO_MODEL_GAIN':'MLP有收益，但完整生成没有满足稳定趋势门槛。',
        'MODEL_LEVEL_GAIN':'完整四负载Token通过，两个进程配对显示超出本轮默认漂移的改善。',
        'NUMERICAL_FAILURE':'完整生成出现Token差异，停止性能晋级。',
        'ENVIRONMENT_BLOCKED':'运行、环境或证据完整性门槛未通过，不能形成硬件性能结论。'}[conclusion]
    env=read('environment.json',{})
    sections=[('1. Executive conclusion',conclusion+' — '+explanation),
      ('2. Runtime identity',json.dumps(dict(identity=identity,environment=env),ensure_ascii=False,indent=2)),
      ('3. Real MLP GEMM semantics','见 semantics.json（全部27层）与 real-calls.pt（0/13/26层）。Y=X_flat @ W.T+bias；实际M/stride/布局以该文件为准。不存在时为 NOT_RUN。'),
      ('4. Candidate inventory','见 candidate-inventory.json 与 environment.json。只筛 rocBLAS SGEMM/枚举gemm_ex；hipBLASLt/TunableOp为能力盘点，未声称其候选不可用或已穷尽。8880明确排除。'),
      ('5. Operator benchmark','见 operator-results.json：全部候选correctness、4-block pilot、最多2个独立8-block confirmation及所有原始wall/enqueue时间。计入分配、bias和setup；不报告裸Kernel加速。'),
      ('6. Numerical comparison','算子 rtol=1e-4/atol=1e-5 仅为筛选标准；记录逐bit、abs/relative（分母下限1e-12）、NaN/Inf及重复性。失败候选拒绝，不以allclose代替Token。'),
      ('7. MLP-level benchmark','见 mlp-results.json；未生成则 NOT_RUN。custom GELU保持不变；分量和setup是独立诊断，不与MLP墙钟相加。'),
      ('8. Model-level benchmark',json.dumps(dict(complete=model_complete,loads=model_summary,counts=audit['model']),ensure_ascii=False,indent=2)),
      ('9. Interpretation','所有收益限定实际测试M、层和上下文。Gate1/2采用未过滤与预声明8-MAD过滤均获益；原始异常值保留。完整模型仅两个进程配对，不能推广成跨环境承诺。来源/setup解释以原始结果为准；没有设备证据不作归因。\n'+json.dumps(audit.get('model_aggregate',{}),ensure_ascii=False)),
      ('10. Next action',next_action+' 不自动merge。')]
    (out/'REPORT.md').write_text('\n\n'.join('## '+title+'\n\n'+body for title,body in sections)+'\n')
    # Exact session only. This is a derived index, never replaces raw evidence.
    write(out/'evidence-index.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
                                   if p.is_file() and p.name!='evidence-index.json'})
    print(conclusion+'\nREPORT='+str(out/'REPORT.md'))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path)
    args=p.parse_args();review(args.session.resolve())
