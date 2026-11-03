"""New routing candidate; keep every numerical performance threshold unchanged."""
from copy import deepcopy
from load23.confirm_policy import POLICY as ORIGINAL_POLICY, summarize_confirmation

POLICY = deepcopy(ORIGINAL_POLICY)
POLICY['candidate'] = 'scoped-joined-v1'
POLICY['arms']['C'] = 'attention plus F168 only at B8/cap288 and B4/cap544,576'
POLICY['local_evidence'] = 'Unchanged operator kernels only; no inherited candidate PASS; new full Tokens, lifecycle and mirrors required'
POLICY['engineering'] = 'Process-lifetime allocator peaks and whole steady _allocate timings collected after benchmark; no automatic Merge'


def summarize_scoped(samples):
    report = summarize_confirmation(samples)
    report['decision'] = dict(COMBINATION_CONFIRMED='SCOPED_PERFORMANCE_CONFIRMED',
        ATTENTION_CONFIRMED_COMBINATION_NO_GAIN='ATTENTION_CONFIRMED_SCOPED_NO_GAIN',
        NO_GO_CONFIRMATION='NO_GO_SCOPED')[report['decision']]
    report.update(candidate='scoped-joined-v1', policy=POLICY,
                  engineering_acceptance='REQUIRES_REVIEW_NOT_AUTOMATIC_MERGE')
    return report
