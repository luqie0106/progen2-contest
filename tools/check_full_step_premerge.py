#!/usr/bin/env python3
"""Dependency-free two-session premerge evidence regression tests, not DCU proof."""
import copy
from pathlib import Path
import tempfile

from mlp_native_common import write,sha
from mlp_integration_abccba import read
import full_step_premerge as m


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid evidence accepted')


def fixture(root,round_name,session_id):
    cases=read(m.ROOT,'public_test_data/public_cases.json')['loads']
    root.mkdir();write(root/'cases.json',dict(loads=cases));write(root/'config.json',m.CONFIG)
    source_ids={'public_test_data/public_cases.json':sha(root/'cases.json')}
    source_ids.update({entry+'/solution.py':m.V4_SHA if side=='B' else 'mock' for side,entry in m.ENTRIES.items()})
    write(root/'identity.json',dict(head='same',sources=source_ids));write(root/'identity-after.json',dict(head='same',sources=source_ids))
    hour='01' if round_name=='round01' else '03'
    write(root/'launcher.json',dict(round=round_name,host='mock-host',os_session_id=session_id,
                                   started_utc='2026-11-02T'+hour+':00:00.000000+00:00'))
    write(root/'finished.json',dict(utc='2026-11-02T'+hour+':30:00.000000+00:00'))
    stages=['tokens-'+s for s in m.ENTRIES]+m.ORDER
    write(root/'processes.json',[dict(stage=s,exit_code=0) for s in stages])
    def diag(side,b,l,g,capture=1):
        if side=='A':return None
        result=dict(mode='external-v4' if side=='B' else 'graph',graph_present=True,graph_object_id=43,
                    capacity=l+g,counter=g,position=l+g-1,visible=l+g-1,all_kv_fp32=True,kv_pointers=list(range(54)))
        if side=='C':result.update(request=dict(batch=b,prefix=l,generated=g),replay_calls=g-1,capture_count=capture)
        return result
    for stage in stages:
        side=stage[-1] if stage.startswith('tokens-') else stage[0];out=root/stage;out.mkdir()
        runtime=dict(entry=m.ENTRIES[side],entry_sha256=m.V4_SHA if side=='B' else 'mock',
                     assets={},tokenizer_sha256='mock',model_source_sha256='mock',model_config={})
        if side=='C':runtime['native']={}
        write(out/'runtime.json',runtime);write(out/'environment-after.json',dict(torch='mock'))
        if stage.startswith('tokens-'):
            write(out/'outputs.json',[dict(load=c['id'],outputs=c['reference_outputs'],
                  diagnostics=diag(side,c['batch_size'],c['prefix_tokens'],c['new_tokens'])) for c in cases])
            write(out/'lifecycle.json',[dict(request=r,outputs=['A'*r['tokens']]*r['batch'],
                  diagnostics=diag(side,r['batch'],r['length'],r['tokens'])) for r in m.lifecycle(cases)])
            if side=='C':write(out/'kernel-check.json',dict(status='PASS',cases=[dict(batch=b,position=p,mode=mode,bitwise=True)
                for b in (1,4,8) for p in (0,31,287,575,1023) for mode in ('eager','graph')]))
        else:
            records=[]
            for i,c in enumerate(cases):
                for phase in ['reference']+['warmup']*3+['measured']*5:
                    records.append(dict(load=c['id'],phase=phase,outputs=c['reference_outputs'],
                        diagnostics=diag(side,c['batch_size'],c['prefix_tokens'],c['new_tokens'],i+1)))
            write(out/'outputs.json',records)
            raw=out/'raw'/'exact';raw.mkdir(parents=True)
            write(raw/'result.json',dict(status='completed',warmup_per_load=3,repeat_per_load=5,
                loads=[dict(load_id=c['id'],runs=[dict(time_s={'A':3.,'B':2.,'C':1.}[side],
                    same=c['batch_size']*c['new_tokens'],total=c['batch_size']*c['new_tokens']) for _ in range(5)]) for c in cases]))
    seal(root)


def seal(root):
    write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*')
                                     if p.is_file() and p.name!='evidence-sha256.json'})


def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);a,b=root/'one',root/'two';fixture(a,'round01',1);fixture(b,'round02',2)
        result=m.compare(a,b)
        assert result['status']=='PREMERGE_EVIDENCE_READY_FOR_REVIEW'
        assert result['merge_accept'] is False
        assert result['round01']['merge_accept'] is False and result['round02']['merge_accept'] is False
        m.repeat_preflight(a,read(b,'launcher.json'),read(b,'identity.json'))
        rejected(lambda:m.repeat_preflight(a,read(a,'launcher.json'),read(a,'identity.json')))
        launcher=read(b,'launcher.json');bad=dict(launcher,os_session_id=1);write(b/'launcher.json',bad);seal(b)
        rejected(lambda:m.compare(a,b));write(b/'launcher.json',launcher);seal(b)
        original=read(b/'B1','outputs.json');bad=copy.deepcopy(original);bad[4]['diagnostics']['graph_present']=False
        write(b/'B1'/'outputs.json',bad);seal(b);rejected(lambda:m.review(b))
        write(b/'B1'/'outputs.json',original);seal(b)
        env=read(b/'C1','environment-after.json');write(b/'C1'/'environment-after.json',dict(torch='different'));seal(b)
        rejected(lambda:m.compare(a,b));write(b/'C1'/'environment-after.json',env);seal(b)
        bad=copy.deepcopy(original);s=bad[4]['outputs'][0];bad[4]['outputs'][0]=('A' if s[0]!='A' else 'C')+s[1:]
        write(b/'B1'/'outputs.json',bad);seal(b);rejected(lambda:m.review(b))
        write(b/'B1'/'outputs.json',original);seal(b)
        assert m.compare(a,b)['merge_accept'] is False
        (b/'B1'/'outputs.json').write_text('[]');rejected(lambda:m.review(b))
    print('PASS: two-session evidence, separate sessions, v4 Graph fallback, environment/token/manifest rejection; final merge_accept always false; hardware NOT_RUN')


if __name__=='__main__':main()
