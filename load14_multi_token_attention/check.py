"""Offline checks for saved four-load outputs, request routes and raw timings."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from load14_multi_token_attention.run import POLICY,read,stage_check,summarize


def check(run):
    if (run/'exit-code.txt').read_text().strip()!='0':
        raise ValueError('Run failed; inspect failure.txt and the printed stage log')
    if read(run/'policy.json')!=POLICY:
        raise ValueError('Unexpected frozen policy')
    for name,digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    cases=read(run/'cases.json')['loads']
    for stage,entry in (('tokens-A','control'),('tokens-B','candidate')):
        stage_check(run/stage,'tokens',entry,cases)
    raws={}
    report=read(run/'report.json')
    for stages,label in ((POLICY['screen'],'screen'),(POLICY['confirmation'],'confirmation')):
        for stage in stages:
            raws[stage]=stage_check(run/stage,'bench','control' if stage.startswith('A') else 'candidate',cases)
        summary=summarize(raws,stages)
        saved=read(run/(label+'.json'))
        for key,value in summary.items():
            if isinstance(value,float):
                if not math.isclose(saved[key],value,rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('Timing aggregate mismatch: '+key)
            elif saved[key]!=value:
                raise ValueError('Timing summary mismatch: '+key)
        expected=(('PERFORMANCE_CANDIDATE' if label=='confirmation' else 'POSITIVE_SCREEN')
                  if summary['positive'] else 'NO_GAIN')
        if saved['decision']!=expected:
            raise ValueError('Performance decision mismatch')
        if not summary['positive']:
            break
    if saved!=report:
        raise ValueError('Final report mismatch')
    print('OFFLINE_CHECK_PASS',report['decision'],'four public loads exact; route checks pass')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    check(args.run)
