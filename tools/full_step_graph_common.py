"""Frozen full-step experiment policy and dependency-free numerical evidence checks."""
import math
import statistics as S

BASE='b00fb93'
ENTRIES=dict(A='mlp_block_dispatch',B='full_step_eager',C='full_step_graph')
ORDER=['A1','B1','C1','C2','B2','A2']
CONFIG=dict(base=BASE,entries=ENTRIES,order=ORDER,seed=20261101,warmup=3,repeat=5,
            token_gate='four full public loads then five 8-token lifecycle requests without caller reset',
            decision='Every load: both mirrored C/A and C/B process means faster, and all C samples below all A and B samples',
            profiler=False,automatic_retry=False,automatic_merge=False,merged_gemm=False)


def lifecycle(cases):
    a,b=cases[:2]
    return [dict(batch=a['batch_size'],prefixes=a['prefixes'],length=a['prefix_tokens'],tokens=8),
            dict(batch=a['batch_size'],prefixes=a['warmup_prefixes'],length=a['prefix_tokens'],tokens=8),
            dict(batch=a['batch_size'],prefixes=a['prefixes'],length=a['prefix_tokens'],tokens=8),
            dict(batch=b['batch_size'],prefixes=b['prefixes'],length=b['prefix_tokens'],tokens=8),
            dict(batch=a['batch_size'],prefixes=a['prefixes'],length=a['prefix_tokens'],tokens=8)]


def check_progress(diag,side,batch,length,tokens):
    if side=='A':
        if diag is not None:raise ValueError('Unexpected diagnostics on current control')
        return
    expected=dict(request=dict(batch=batch,prefix=length,generated=tokens),
                  mode='graph' if side=='C' else 'eager',capacity=length+tokens,
                  replay_calls=tokens-1 if side=='C' else 0,counter=tokens,
                  position=length+tokens-1,visible=length+tokens-1,all_kv_fp32=True)
    for key,value in expected.items():
        if diag.get(key)!=value:raise ValueError('Device progression differs: '+key)
    if (side=='B' and diag['graph_present']) or (side=='C' and tokens>1 and not diag['graph_present']):
        raise ValueError('Graph presence differs')
    if len(diag['kv_pointers'])!=54 or len(set(diag['kv_pointers']))!=54:
        raise ValueError('Expected distinct storages for all 54 KV buffers')


def summarize(times):
    rows=[]
    for load,stages in times.items():
        if set(stages)!=set(ORDER):raise ValueError('Incomplete stages')
        if any(len(xs)!=5 or any(not math.isfinite(x) or x<=0 for x in xs) for xs in stages.values()):
            raise ValueError('Expected five finite positive timings per stage/load')
        values={s:stages[s+'1']+stages[s+'2'] for s in ENTRIES}
        means={s:S.mean(xs) for s,xs in values.items()}
        comparisons={}
        for control in ('A','B'):
            pairs=[S.mean(stages['C'+n])-S.mean(stages[control+n]) for n in ('1','2')]
            separated=max(values['C'])<min(values[control])
            comparisons['C_vs_'+control]=dict(time_reduction_percent=100*(1-means['C']/means[control]),
                per_load_score_increase_percent=100*(means[control]/means['C']-1),
                mirrored_differences_s=pairs,separated=separated,
                passed=separated and all(d<0 for d in pairs))
        rows.append(dict(load=load,time_mean_s=means,raw_times=stages,comparisons=comparisons))
    if len(rows)!=4:raise ValueError('Need four loads')
    passed=all(c['passed'] for r in rows for c in r['comparisons'].values())
    return dict(decision='PERFORMANCE_CANDIDATE' if passed else 'INCONCLUSIVE_OR_NO_GAIN',loads=rows,
                rule=CONFIG['decision'],official_score='NOT_COMPUTABLE: field-best times unavailable',
                comparison='Per-load repeated benchmark means; not official evaluator points',merge='NOT_DONE')
