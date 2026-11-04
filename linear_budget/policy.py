"""Fixed diagnostic scope; no new inference candidate or Merge decision."""
import math
import statistics as S

BASE = 'bb6274bb5e5f4bb4d73affc6934e227a7f0e64fe'
ROLES = ('joined', 'out_proj', 'fc_out')
POSITIONS = {'load2_b8_l32_g256': [32,159,286], 'load3_b4_l32_g512': [32,287,542]}
TARGETS = {'load2_b8_l32_g256': .4, 'load3_b4_l32_g512': .9}
POLICY = dict(base=BASE, entry='load23_scoped', positions=POSITIONS, targets_s=TARGETS,
              layers=list(range(27)), roles=list(ROLES), samples=20,
              benchmark=dict(warmup=3,repeat=5,loads=list(POSITIONS)),
              streaming_bytes=[512*1024**2,2*1024**3], automatic_retry=False,
              physical_hbm_bytes='NOT_MEASURED', profiler=False,
              interpretation='Diagnostic stream elapsed time and logical bytes only; not a physical roofline or additive attribution')


def stats(xs):
    if len(xs) != 20 or any(not math.isfinite(x) or x <= 0 for x in xs):
        raise ValueError('Expected all 20 positive finite event samples')
    return dict(median_ms=S.median(xs),min_ms=min(xs),max_ms=max(xs),samples_ms=xs)


def summarize(raw, benchmark):
    if raw['policy'] != POLICY: raise ValueError('Diagnostic policy changed')
    if benchmark['status'] != 'completed' or benchmark['warmup_per_load'] != 3 or benchmark['repeat_per_load'] != 5:
        raise ValueError('Incomplete original benchmark')
    if [r['load_id'] for r in benchmark['loads']] != list(POSITIONS): raise ValueError('Benchmark loads differ')
    if raw['graph_tokens_exact'] is not True or raw['sampled_tokens_exact'] is not True:
        raise ValueError('Full output validation missing')
    if len(raw['streaming']) != 4: raise ValueError('Incomplete streaming reference')
    stream=[]
    for row in raw['streaming']:
        if row['validated'] is not True: raise ValueError('Streaming output failed')
        if row['size_bytes'] not in POLICY['streaming_bytes'] or row['kind'] not in ('copy','read_reduce'):
            raise ValueError('Unexpected streaming configuration')
        summary=stats(row['samples_ms'])
        logical=row['size_bytes']*(2 if row['kind']=='copy' else 1)
        stream.append(dict(kind=row['kind'],size_bytes=row['size_bytes'],**summary,
                           logical_GBps=logical/(summary['median_ms']*1e6)))
    if {(r['kind'],r['size_bytes']) for r in stream} != {(k,n) for k in ('copy','read_reduce') for n in POLICY['streaming_bytes']}:
        raise ValueError('Missing/duplicate streaming configuration')
    rows=[]
    for case in benchmark['loads']:
        name=case['load_id']; runs=case['runs']
        if len(runs)!=5 or any(not r['exact_match'] or r['same']!=r['total'] or not math.isfinite(r['time_s']) or r['time_s']<=0 for r in runs):
            raise ValueError('Invalid original benchmark samples/Tokens')
        if any(r['compile']['new_backend_invocations']!=0 for r in runs): raise ValueError('Compile in timed generation')
        measurements=[r for r in raw['linear'] if r['load']==name]
        if len(measurements)!=12 or {(r['position'],r['kind']) for r in measurements} != {(p,k) for p in POSITIONS[name] for k in (*ROLES,'interleaved')}:
            raise ValueError('Missing/duplicate linear sweeps')
        linear=[]
        for r in measurements:
            if r['layers']!=list(range(27)): raise ValueError('Not a full 27-layer rotation')
            if r['sample_layout_exact'] is not True: raise ValueError('Sampled layout changed')
            s=stats(r['samples_ms'])
            if r['weight_bytes']<=0: raise ValueError('Missing logical weight size')
            linear.append(dict(position=r['position'],kind=r['kind'],weight_bytes=r['weight_bytes'],**s,
                               logical_weight_GBps=r['weight_bytes']/(s['median_ms']*1e6)))
        steps=[r for r in raw['steps'] if r['load']==name]
        if len(steps)!=3 or {r['position'] for r in steps}!=set(POSITIONS[name]) or any(r['token_exact'] is not True for r in steps):
            raise ValueError('Missing/failed real full-step Graph check')
        weight_sizes={r['weight_bytes'] for r in linear if r['kind']=='interleaved'}
        if len(weight_sizes)!=1: raise ValueError('Inconsistent weight byte model')
        weight=weight_sizes.pop(); count=case['new_tokens']-1; target=TARGETS[name]
        models=[dict(buffer_bytes=r['size_bytes'],conditional_weight_only_s=count*weight/(r['logical_GBps']*1e9))
                for r in stream if r['kind']=='read_reduce']
        mean=S.mean(r['time_s'] for r in runs)
        rows.append(dict(load=name,benchmark_mean_s=mean,target_s=target,required_speedup=mean/target,
                         target_complete_generation_average_ms=1000*target/case['new_tokens'],
                         conditional_weight_bytes_per_step=weight,
                         conditional_required_weight_TBps=count*weight/target/1e12,
                         conditional_streaming_models=models,linear=linear,
                         steps=[dict(position=r['position'],**stats(r['samples_ms'])) for r in steps]))
    if len(raw['linear'])!=24 or len(raw['steps'])!=6: raise ValueError('Unexpected diagnostic rows')
    return dict(status='DIAGNOSTIC_COMPLETE',loads=rows,streaming=stream,policy=POLICY,
                physical_hbm_bytes=None,occupancy=None,merge='NOT_REQUESTED',
                warning='Stream models are conditional, not measured HBM traffic or rigorous lower bounds. Isolated sweeps cannot be added as full-model attribution.')
