"""Offline four-load reference, routing, capture and performance recomputation."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from load14_load23_scoped.run import POLICY,check_captures,summarize
from load14_multi_token_attention.run import read,stage_check


def check(run):
    if (run/'exit-code.txt').read_text().strip()!='0' or read(run/'policy.json')!=POLICY:
        raise ValueError('Failed run or unexpected policy')
    for name,digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    cases=read(run/'cases.json')['loads']
    for stage,entry in (('tokens-A','control'),('tokens-B','candidate')):
        stage_check(run/stage,'tokens','candidate',cases)
        check_captures(run/stage,entry)
    raws={}
    for stages,label in ((POLICY['screen'],'screen'),(POLICY['confirmation'],'confirmation')):
        for stage in stages:
            raws[stage]=stage_check(run/stage,'bench','candidate',cases)
            check_captures(run/stage,'control' if stage.startswith('A') else 'candidate')
        calculated=summarize(raws,stages)
        saved=read(run/(label+'.json'))
        for key,value in calculated.items():
            if isinstance(value,float):
                if not math.isclose(saved[key],value,rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('Performance aggregate mismatch: '+key)
            elif saved[key]!=value:
                raise ValueError('Performance summary mismatch: '+key)
        expected=(('PERFORMANCE_CANDIDATE' if label=='confirmation' else 'POSITIVE_SCREEN')
                  if calculated['positive'] else 'NO_GAIN')
        if saved['decision']!=expected:
            raise ValueError('Performance decision mismatch')
        if not calculated['positive']:
            break
    if saved!=read(run/'report.json'):
        raise ValueError('Final report mismatch')
    print('OFFLINE_CHECK_PASS',saved['decision'],'four-load Tokens and actual capture routes pass')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    args=p.parse_args()
    check(args.run)
