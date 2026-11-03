"""Frozen, dependency-free policy for the two independent experiments."""
import math
import statistics as S

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
ORDER = ('A1', 'B1', 'B2', 'A2')
POLICY = dict(base=BASE, order=list(ORDER), warmup=3, repeat=5,
              local_joined='Exact tensors; >=1% aggregate reduction for each B1/B4/B8; every sample regression <1%',
              local_attention='FP32 allclose atol=rtol=1e-4; >=3% aggregate reduction B8; every sample regression <1%',
              joined='Load2 and Load3 each >=1% mean reduction, both mirrors positive; all other loads regress <1%; sum decreases',
              attention='Load2 >=1% mean reduction, both mirrors positive; all other loads regress <1%; sum decreases',
              tokens='All public and timed Tokens exact; five lifecycle requests; Graph/KV/compile/runtime gates',
              profiler=False, automatic_retry=False, automatic_merge=False)


def summarize(samples, variant):
    rows = []
    if len(samples) != 4: raise ValueError('Expected four loads')
    for name, stages in samples.items():
        if set(stages) != set(ORDER): raise ValueError('Missing ABBA stages')
        if any(len(xs) != 5 or any(not math.isfinite(x) or x <= 0 for x in xs) for xs in stages.values()):
            raise ValueError('Invalid raw timings')
        a, b = (S.mean(stages[side+'1']+stages[side+'2']) for side in ('A', 'B'))
        mirrors = [100*(1-S.mean(stages['B'+n])/S.mean(stages['A'+n])) for n in ('1', '2')]
        rows.append(dict(load=name, control_mean_s=a, candidate_mean_s=b,
                         reduction_pct=100*(1-b/a), mirrors_pct=mirrors,
                         separated=max(stages['B1']+stages['B2']) < min(stages['A1']+stages['A2']), samples_s=stages))
    targets = (1, 2) if variant == 'joined' else (1,)
    positive = (all(rows[i]['reduction_pct'] >= 1 and min(rows[i]['mirrors_pct']) > 0 for i in targets)
                and all(r['reduction_pct'] > -1 for r in rows)
                and sum(r['candidate_mean_s'] for r in rows) < sum(r['control_mean_s'] for r in rows))
    return dict(decision='POSITIVE_CANDIDATE' if positive else 'NO_GAIN', loads=rows,
                variant=variant, policy=POLICY, official_score='NOT_MEASURED', merge='NOT_DONE')
