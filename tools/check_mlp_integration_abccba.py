#!/usr/bin/env python3
"""CPU-only policy/evidence checks; never hardware acceptance."""
import copy
import tempfile
from pathlib import Path
from unittest.mock import patch

import mlp_integration_abccba as m


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid evidence accepted')


def main():
    times={str(i):{s:[{'A':3.,'B':2.,'C':1.}[s[0]]]*5 for s in m.ORDER} for i in range(4)}
    assert m.summary(times)['decision']=='PERFORMANCE_CANDIDATE'
    bad=copy.deepcopy(times);bad['0']['C2']=[2.1]*5
    assert m.summary(bad)['decision']=='INCONCLUSIVE'
    bad=copy.deepcopy(times)
    for stages in bad.values():stages['C1']=stages['C2']=[4.]*5
    assert m.summary(bad)['decision']=='NO_MEASURABLE_GAIN'
    bad=copy.deepcopy(times);bad['0']['A1'][0]=float('nan')
    rejected(lambda:m.summary(bad))
    cases=[dict(id=str(i),batch_size=1,new_tokens=2,prefixes=['AC'],reference_outputs=['AC']) for i in range(4)]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        m.write(root/'config.json',m.CONFIG);m.write(root/'identity.json',{});m.write(root/'identity-after.json',{})
        m.write(root/'cases.json',dict(loads=cases))
        stages=['tokens-'+s for s in m.ENTRIES]+m.ORDER
        processes=[dict(stage=s,exit_code=0) for s in stages];m.write(root/'processes.json',processes)
        for stage in stages:
            out=root/stage;out.mkdir()
            side=stage[-1] if stage.startswith('tokens-') else stage[0]
            m.write(out/'environment-after.json',dict(torch='mock'))
            runtime=dict(entry=m.ENTRIES[side],assets={},tokenizer_sha256='mock')
            if side=='C':runtime['native']={}
            m.write(out/'runtime.json',runtime)
            count=1 if stage.startswith('tokens-') else 5
            m.write(out/'outputs.json',[dict(load=c['id'],phase='measured',outputs=['AC']) for c in cases for _ in range(count)])
            if count==5:
                raw=out/'raw'/'exact-run';raw.mkdir(parents=True)
                m.write(raw/'result.json',dict(status='completed',warmup_per_load=3,repeat_per_load=5,
                    loads=[dict(load_id=c['id'],runs=[dict(time_s=times[c['id']][stage][j],same=2,total=2,exact_match=True)
                                                   for j in range(5)]) for c in cases]))
        with patch.object(m,'validate_cases'):
            assert m.review(root,False)['decision']=='PERFORMANCE_CANDIDATE'
            target=root/'C2'/'outputs.json';outputs=m.read(root/'C2','outputs.json')
            bad=copy.deepcopy(outputs);bad[0]['outputs']=['AA'];m.write(target,bad)
            rejected(lambda:m.review(root,False));m.write(target,outputs)
            m.write(root/'C2'/'environment-after.json',dict(torch='different'))
            rejected(lambda:m.review(root,False));m.write(root/'C2'/'environment-after.json',dict(torch='mock'))
            m.write(root/'processes.json',processes[::-1]);rejected(lambda:m.review(root,False))
            m.write(root/'processes.json',processes)
            m.write(root/'evidence-sha256.json',{str(p.relative_to(root)):m.sha(p) for p in root.rglob('*') if p.is_file()})
            assert m.review(root)['decision']=='PERFORMANCE_CANDIDATE'
            target.write_text('[]');rejected(lambda:m.review(root))
    print('PASS: CPU synthetic policy, four-load coverage, full outputs, environment, order and manifest rejection; DCU NOT_RUN')


if __name__=='__main__':main()
