"""Prospective full-model gates; old policies/results are untouched."""
from load23.confirm_policy import compare

BASE='8561de76dac17858d6b5a36b4a3f10286ad77f8f'
ORDER=('A1','B1','C1','C2','B2','A2')
POLICY=dict(base=BASE,order=list(ORDER),warmup=3,repeat=5,
            authorized_requests=[[8,32,256],[4,32,512]],
            arms=dict(A='original integration',B='Attention+Joined only for exact Load2/3 requests',
                      C='B plus fixed split-K4 fc_out on exact Load2/3 requests'),
            subset_vs_original='Load2 >=5%, Load3 >=1%; both mirrored means positive, strict sample separation on both targets',
            candidate_vs_original='Load2 >=5%, Load3 >=1%; both mirrored means positive, strict sample separation on both targets',
            candidate_vs_subset='Load2 and Load3 each >=1%; both mirrored means positive, strict sample separation on both targets',
            guards='Every comparison/load: pooled mean and each mirror regression strictly <1%; sum of means decreases',
            numeric='New full public and timed Tokens exact; original five-request lifecycle; six extra same-capacity route-switch requests',
            local_evidence='Reuse unchanged split-K4 local numeric gate and verified compiler binaries only; no inherited full-model PASS',
            profiler=False,automatic_retry=False,automatic_merge=False)


def summarize(samples):
    if any(set(v)!=set(ORDER) for v in samples.values()):raise ValueError('Missing full six-process evidence')
    comparisons=dict(subset_vs_original=compare(samples,'A','B',{1:5,2:1},(1,2)),
                     candidate_vs_original=compare(samples,'A','C',{1:5,2:1},(1,2)),
                     candidate_vs_subset=compare(samples,'B','C',{1:1,2:1},(1,2)))
    return dict(decision='FULL_CANDIDATE_PASS_PENDING_MERGE_REVIEW' if all(x['passed'] for x in comparisons.values()) else 'NO_GO_FULL_CANDIDATE',
                comparisons=comparisons,policy=POLICY,engineering_acceptance='REQUIRES_REVIEW',
                merge='NOT_DONE',official_score='NOT_MEASURED')
