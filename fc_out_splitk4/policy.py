"""Fixed first experiment, without tuning, fallback, or full-model promotion."""
import math
import statistics as S
from linear_budget.policy import POSITIONS

BASE='4f2fd6a25042172e0b93ea7468ad2d0d01044946'
ORDER=('A1','B1','B2','A2')
POLICY=dict(base=BASE,positions=POSITIONS,layers=list(range(27)),batches=[4,8],
            splits=4,split_k=1536,block_m=16,block_n=64,block_k=64,
            merge='(partial0+partial1)+(partial2+partial3), then bias',
            input_precision='ieee',enable_fp_fusion=False,
            atol=1e-5,rtol=1e-4,numerical_repeats=3,
            numeric_gate='All 162 real inputs finite/allclose to first native output; candidate repeats bitwise equal; native variation recorded, never cherry-picked',
            order=list(ORDER),samples_per_stage=20,
            performance_gate='Every load and sampled position: pooled mean reduction >=5%, both mirrored means positive; all numerical gates pass',
            inference='NOT_INSTALLED',full_tokens='NOT_RUN_FOR_CANDIDATE',profiler=False,
            automatic_retry=False,automatic_tuning=False,automatic_merge=False)


def summarize(raw):
    if raw['policy']!=POLICY:raise ValueError('Frozen experiment policy differs')
    expected={(name,p,l) for name,ps in POSITIONS.items() for p in ps for l in range(27)}
    ids=[(r['load'],r['position'],r['layer']) for r in raw['numerical']]
    if len(ids)!=len(expected) or set(ids)!=expected:raise ValueError('Missing/duplicate numerical inputs')
    if raw['reference_tokens_exact'] is not True:raise ValueError('Reference trajectory not validated')
    if set(raw['kernels'])!={'4','8'} or any(set(v)!={'partial','finish'} for v in raw['kernels'].values()):
        raise ValueError('Missing actual kernel metadata')
    for r in raw['numerical']:
        if not r['finite'] or not r['allclose'] or not r['candidate_repeat_exact']:
            raise ValueError('NUMERICAL_FAILURE: fixed operator gate')
        if r['input_layout_exact'] is not True:raise ValueError('Sample layout changed')
    expected_sweeps={(name,p) for name,ps in POSITIONS.items() for p in ps}
    ids=[(r['load'],r['position']) for r in raw['sweeps']]
    if len(ids)!=6 or set(ids)!=expected_sweeps:raise ValueError('Incomplete full-layer sweeps')
    rows=[]
    for r in raw['sweeps']:
        if r['layers']!=list(range(27)) or set(r['samples_ms'])!=set(ORDER):raise ValueError('Incorrect rotation/order')
        if r['graph_outputs_validated'] is not True:raise ValueError('Captured Graph outputs not checked')
        xs=r['samples_ms']
        if any(len(v)!=20 or any(not math.isfinite(x) or x<=0 for x in v) for v in xs.values()):
            raise ValueError('Invalid raw event samples')
        a,b=(S.mean(xs[s+'1']+xs[s+'2']) for s in ('A','B'))
        mirrors=[100*(1-S.mean(xs['B'+n])/S.mean(xs['A'+n])) for n in ('1','2')]
        reduction=100*(1-b/a)
        rows.append(dict(load=r['load'],position=r['position'],native_mean_ms=a,candidate_mean_ms=b,
                         reduction_pct=reduction,mirrors_pct=mirrors,
                         separated=max(xs['B1']+xs['B2'])<min(xs['A1']+xs['A2']),
                         passed=reduction>=5 and min(mirrors)>0,samples_ms=xs))
    return dict(decision='LOCAL_OPERATOR_PASS' if all(r['passed'] for r in rows) else 'NO_GAIN',
                rows=rows,policy=POLICY,full_candidate_tokens='NOT_RUN',end_to_end='NOT_RUN',
                physical_hbm_bytes=None,occupancy=None,merge='NOT_AUTHORIZED_BY_THIS_PROBE')
