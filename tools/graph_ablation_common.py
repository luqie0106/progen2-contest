"""Frozen, dependency-free experiment policy."""
import statistics
from mlp_native_common import ROOT, git, sha, write

BASE='e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f'
VARIANTS=['no_native_mlp','no_custom_gelu','no_joint','no_expanded','no_grouped_qkv','revive_double_add']
ORDER=['A1','B1','B2','A2']
CONFIG=dict(evidence_version=2,base=BASE,variants=VARIANTS,order=ORDER,warmup=3,repeat=5,seed=20261102,
            scope='one Decode change; identical integrated Prefill; full generation timed',
            gate='four public full-token loads plus five lifecycle requests',
            screen_loads=['load1_b1_l32_g256','load2_b8_l32_g256'],
            threshold='both mirrored process means faster, >1% mean reduction, all ten samples separated',
            retry=False,profiler=False,automatic_merge=False)

def identity():
    names=git('ls-files').splitlines()
    return dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                status=git('status','--porcelain'),
                sources={n:sha(ROOT/n) for n in names if (ROOT/n).is_file() and
                         not n.startswith(('docs/','reports/'))})

def distribution(xs):
    mean=statistics.mean(xs)
    return dict(mean=mean,median=statistics.median(xs),stdev=statistics.stdev(xs),
                cv=statistics.stdev(xs)/mean,min=min(xs),max=max(xs))

def screen(stages):
    a,b=stages['A1'],stages['B1']
    return dict(decision='INCONCLUSIVE',raw_times=stages,A=distribution(a),B=distribution(b),
                reduction_percent=100*(1-statistics.mean(b)/statistics.mean(a)),
                note='Screen only: independent ABBA required')

def classify(stages, revival=False):
    import math
    if set(stages)!=set(ORDER):raise ValueError('Missing ABBA process')
    if any(len(v)!=5 or any(not math.isfinite(x) or x<=0 for x in v) for v in stages.values()):
        raise ValueError('Expected five positive finite samples per process')
    a=stages['A1']+stages['A2'];b=stages['B1']+stages['B2']
    reduction=100*(1-statistics.mean(b)/statistics.mean(a))
    better=(reduction>1 and max(b)<min(a) and all(statistics.mean(stages['B'+n])<statistics.mean(stages['A'+n]) for n in ('1','2')))
    worse=(reduction < -1 and max(a)<min(b) and all(statistics.mean(stages['A'+n])<statistics.mean(stages['B'+n]) for n in ('1','2')))
    decision=('REVIVAL_PERFORMANCE_CANDIDATE' if revival else 'REMOVE_BETTER') if better else (
        ('PERFORMANCE_BLOCKED' if revival else 'KEEP_BETTER') if worse else 'INCONCLUSIVE')
    return dict(decision=decision,reduction_percent=reduction,A_mean=statistics.mean(a),B_mean=statistics.mean(b),raw_times=stages,A=distribution(a),B=distribution(b))
