"""Prospective three-arm confirmation. Prior screen decisions remain unchanged."""
from load23.policy import summarize

ORDER = ('A1', 'T1', 'C1', 'C2', 'T2', 'A2')
POLICY = dict(order=list(ORDER), warmup=3, repeat=5,
              arms=dict(A='original integration', T='attention only', C='attention plus ordinary joined F168'),
              attention_vs_control='Load2 >=5% mean reduction, both mirrors positive, all samples separated',
              combined_vs_control='Load2 >=5%, Load3 >=1%, both mirrors positive and samples separated for both target loads',
              combined_vs_attention='Load3 >=1% mean reduction, both mirrors positive',
              guards='Every comparison: every load mean and each mirror regression <1%; sum of means decreases',
              numerical='All public/timed Tokens exact; five-request lifecycle; Graph/KV/compile/runtime/source gates',
              local_evidence='Reuse accepted 425df48 single-feature local gates; combined full Tokens checked anew',
              profiler=False, automatic_retry=False, automatic_merge=False)


def compare(samples, control, candidate, targets, separated):
    mapped = {load: {side+n: stages[arm+n] for side,arm in (('A',control),('B',candidate)) for n in ('1','2')}
              for load,stages in samples.items()}
    result = summarize(mapped, 'attention')
    rows = result['loads']
    passed = (all(rows[i]['reduction_pct'] >= threshold and min(rows[i]['mirrors_pct']) > 0 for i,threshold in targets.items())
              and all(rows[i]['separated'] for i in separated)
              and all(r['reduction_pct'] > -1 and min(r['mirrors_pct']) > -1 for r in rows)
              and sum(r['candidate_mean_s'] for r in rows) < sum(r['control_mean_s'] for r in rows))
    return dict(passed=passed, control=control, candidate=candidate, loads=rows)


def summarize_confirmation(samples):
    if any(set(stages) != set(ORDER) for stages in samples.values()):
        raise ValueError('Expected six complete confirmation stages')
    comparisons = dict(attention_vs_control=compare(samples,'A','T',{1:5},(1,)),
                       combined_vs_control=compare(samples,'A','C',{1:5,2:1},(1,2)),
                       combined_vs_attention=compare(samples,'T','C',{2:1},()))
    attention = comparisons['attention_vs_control']['passed']
    combined = attention and all(r['passed'] for r in comparisons.values())
    decision = ('COMBINATION_CONFIRMED' if combined else
                'ATTENTION_CONFIRMED_COMBINATION_NO_GAIN' if attention else 'NO_GO_CONFIRMATION')
    return dict(decision=decision, comparisons=comparisons, policy=POLICY,
                official_score='NOT_MEASURED', merge='NOT_DONE')
