#!/usr/bin/env python3
"""Local metric checks only; never DCU or model validation."""
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_draft.metrics import simulate, summarize, aggregate


def independent(hits,k):
    # Simulate a verifier over a mutable remaining suffix.
    remaining=list(hits)
    rounds=accepted=0
    while remaining:
        draft=remaining[:k]
        a=next((i for i,h in enumerate(draft) if not h),len(draft))
        accepted+=a
        del remaining[:a+1]
        rounds+=1
    return rounds,accepted


def main():
    cases=0
    for length in range(1,11):
        for hits in itertools.product((False,True),repeat=length):
            for k in (1,4,8,16):
                s=simulate(hits,k)
                r,a=independent(hits,k)
                assert s['rounds']==r
                assert s['accepted_per_round']==a/r
                assert s['advance_per_round']==length/r
                cases+=1
    assert summarize([1]*10)['mean_run']==0
    assert summarize([0]*10)['max_run']==10
    assert summarize([0,0,1,0,1,0,0,0])['run_histogram']=={'1':1,'2':1,'3':1}
    a=aggregate([summarize([0]*16),summarize([1]*16)])
    assert a['mean_run']==16  # Never join across row boundaries.
    assert a['simulation']['16']['batch_advance']==1
    import torch
    allowed=torch.tensor([7,2,19,0,13])
    scores=torch.tensor([1.,1.,-2.,1.,0.])
    order=torch.argsort(scores,descending=True,stable=True)
    assert allowed[order].tolist()==[7,2,0,13,19]
    assert allowed[scores.argmax()].item()==7
    print(f'PASS: {cases} metric simulations, cross-row aggregation and legal-token ties; local only.')

if __name__=='__main__':
    main()
