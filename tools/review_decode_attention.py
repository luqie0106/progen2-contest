#!/usr/bin/env python3
"""Read this exact session only; recheck raw operator outputs and Benchmark decisions on CPU."""
import argparse
import json
from pathlib import Path
from decode_attention_common import Stop, formal_decision, metrics, screen_decision
from run_decode_attention import benchmark


def review(out):
    read=lambda p:json.loads(p.read_text())
    state=read(out/'review.json')
    result=dict(recorded_decision=state['decision'],stage=state['stage'],formal_abba=state['formal_abba'],
                worker_exit_codes={r['stage']:r.get('exit_code') for r in state['processes']})
    numerical=out/'operator/numerical.json'
    if numerical.exists():
        import torch
        rows=read(numerical);checks=[]
        for row in rows:
            raw=torch.load(numerical.parent/row['raw'],map_location='cpu',weights_only=True)
            check=metrics(torch,raw['output'],raw['reference'])
            check['repeat_equal']=torch.equal(raw['output'].view(torch.int32),raw['repeat'].view(torch.int32))
            if row['passed'] and (not check['passed'] or not check['repeat_equal']):
                raise ValueError('Saved operator output fails frozen tolerance/determinism')
            checks.append(check['passed'] and check['repeat_equal'])
        result['operator_saved_outputs']=dict(completed=len(rows),all_numeric_passed=all(checks),
                                             input_immutability='device-recorded; failing inputs retained')
    if (out/'screen-A/status.json').exists() and (out/'screen-B/status.json').exists():
        if all(read(out/(s+'/status.json')).get('passed') for s in ('screen-A','screen-B')):
            result['screen']=screen_decision(benchmark(out/'screen-A'),benchmark(out/'screen-B'))
            if result['screen']!=state.get('screen'):raise ValueError('Recorded screen decision differs')
    if isinstance(state['formal_abba'],dict):
        actual=formal_decision({s:benchmark(out/s) for s in ('A1','B1','B2','A2')})
        if actual!=state['formal_abba']:raise ValueError('Recorded formal decision differs')
        result['formal_abba']=actual
    if state['decision']=='PERFORMANCE_CANDIDATE':
        if (not isinstance(result['formal_abba'],dict) or not result['formal_abba']['passed']
            or len(rows)!=185 or not all(r['passed'] for r in rows)):
            raise ValueError('Incomplete operator/Graph/formal acceptance')
        cases=read(out/'cases.json')['loads']
        for side in ('A','B'):
            token_rows=read(out/('tokens-'+side)/'tokens.json')
            if len(token_rows)!=4 or any(r['outputs']!=c['reference_outputs'] for r,c in zip(token_rows,cases)):
                raise ValueError('Incomplete exact public Token evidence')
        control=read(out/'tokens-A/lifecycle.json');candidate=read(out/'tokens-B/lifecycle.json')
        if len(control)!=5 or len(candidate)!=5 or any(a['outputs']!=b['outputs'] for a,b in zip(control,candidate)):
            raise ValueError('Incomplete request-independence evidence')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path);args=p.parse_args()
    print(json.dumps(review(args.session.resolve()),ensure_ascii=False,indent=2))
