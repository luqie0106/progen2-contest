#!/usr/bin/env python3
"""Recompute Gate 0 from saved legal logits and check measured Gate 1 arithmetic."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_draft.metrics import LAYERS,summarize,aggregate


def main():
    import torch
    run=Path(sys.argv[1])
    result=json.loads((run/'result.json').read_text(encoding='utf-8'))
    for load in result['gate0']:
        raw=torch.load(run/(load['id']+'.pt'),map_location='cpu',weights_only=False)
        logits=raw['restricted_logits']
        assert torch.isfinite(logits).all()
        order=torch.argsort(logits,dim=-1,descending=True,stable=True)
        ranked=raw['allowed_ids'][order]
        ranks=(ranked==raw['truth'][:,None,:,None]).long().argmax(-1)
        assert torch.equal(ranks,raw['ranks']) and torch.all(ranks[:,-1]==0)
        rows={str(n):[summarize(ranks[row,j].tolist()) for row in range(ranks.shape[0])]
              for j,n in enumerate(LAYERS)}
        assert rows==load['rows']
        assert {n:aggregate(r) for n,r in rows.items()}==load['aggregate']
    for load in result['gate1']:
        for w in load['windows']:
            assert w['lockstep_advance']==min(w['advance_per_row'])
            cost=(w['modes']['graph']['median_ms']+w['modes']['graph']['state_copy_ms']+
                  w['verify']['graph']['median_ms'])/w['lockstep_advance']
            assert abs(cost-w['effective_ms_per_token'])<1e-9
    assert result['gate0'], 'No hardware metrics to check'
    print('Saved metric arithmetic PASS; decision='+result['decision']+'; does not certify unmeasured costs.')

if __name__=='__main__':
    main()
