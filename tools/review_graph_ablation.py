#!/usr/bin/env python3
"""Recompute gates, raw ABBA statistics and the exact session manifest offline."""
import argparse
import json
from pathlib import Path
import sys
from mlp_native_common import sha,ROOT
sys.path.insert(0,str(ROOT))
from graph_ablation_common import CONFIG,ORDER,VARIANTS,classify,screen
from full_step_graph_common import check_progress,lifecycle
from graph_ablation_evidence import verify_case

def read(p):return json.loads(p.read_text())

def gate(out,cases):
    rows=read(out/'outputs.json')
    if [r['load'] for r in rows]!=[c['id'] for c in cases]:raise ValueError('Incomplete full-token gate')
    for r,c in zip(rows,cases):
        if r['outputs']!=c['reference_outputs']:raise ValueError('NUMERICAL_FAILURE: saved full tokens')
        check_progress(r['diagnostics'],'C',c['batch_size'],c['prefix_tokens'],c['new_tokens'])
    extra=read(out/'lifecycle.json')
    requests=lifecycle(cases)
    if len(extra)!=5:raise ValueError('Incomplete lifecycle')
    for r,q in zip(extra,requests):
        if r['request']!=q:raise ValueError('Lifecycle request differs')
        check_progress(r['diagnostics'],'C',q['batch'],q['length'],q['tokens'])
    if extra[0]['outputs']!=extra[2]['outputs'] or extra[0]['outputs']!=extra[4]['outputs']:
        raise ValueError('State leak')
    first,second,third,_,last=[r['diagnostics'] for r in extra]
    if not (first['kv_pointers']==second['kv_pointers']==third['kv_pointers'] and
            first['capture_count']==second['capture_count']==third['capture_count'] and
            last['capture_count']==third['capture_count']+2):raise ValueError('Lifecycle capture/pointer reuse differs')
    op=read(out/'operator-gate.json')
    runtime=read(out/'runtime.json')
    context=runtime['max_positions']
    if type(context)!=int or context<=576:raise ValueError('Invalid model context boundary')
    expected=[(b,p,m) for b in (1,4,8) for p in (0,31,287,575,context-1) for m in ('eager','graph')]
    rope=[r for r in op if 'position' in r]
    if [(r['batch'],r['position'],r['mode']) for r in rope]!=expected:
        raise ValueError('Incomplete or reordered RoPE batch/position/mode coverage')
    for row in rope:
        b,p,m=row['batch'],row['position'],row['mode']
        verify_case(out,row,'rope-B%d-P%d-%s'%(b,p,m),dict(kind='rope',batch=b,position=p,mode=m),
                    ('query','key','reference_sin','reference_cos','decode_sin','decode_cos'),2)
    is_add=runtime['variant']=='revive_double_add'
    add=[r for r in op if 'double_add_batch' in r]
    if len(op)!=30+(3 if is_add else 0) or [r['double_add_batch'] for r in add]!=([1,4,8] if is_add else []):
        raise ValueError('Incomplete operator gate')
    if is_add:
        for row in add:
            batch=row['double_add_batch']
            verify_case(out,row,'double-add-B%d'%batch,dict(kind='double-add',batch=batch),('a','m','x'),1)
            compiler_gate(out/('double-add-B%d'%batch)/'compiled')
        rows=read(out/'real-add-gate.json')
        if [(r['load'],r['layer']) for r in rows]!=[(c['id'],i) for c in cases for i in range(27)]:
            raise ValueError('Missing real ordered-add bit gate')
        for row in rows:
            load,layer=row['load'],row['layer']
            verify_case(out,row,'real-add-%s-L%d'%(load,layer),dict(kind='real-add',load=load,layer=layer),('a','m','x'),1)
    return dict(full_tokens='PASS',lifecycle='PASS',operator='PASS')

def compiler_gate(folder):
    import tempfile
    import types
    from graph_ablation.artifacts import artifacts
    compiled=types.SimpleNamespace(metadata=read(folder/'metadata.json'),
        asm={p.name.removeprefix('kernel.'):p.read_bytes() for p in folder.glob('kernel.*')})
    with tempfile.TemporaryDirectory() as d:
        actual=artifacts(compiled,Path(d),'nan-right')
    if actual!=read(folder/'gate.json') or not actual['passed']:raise ValueError('Compiler gate recomputation failed')

def environment_key(out):
    runtime=read(out/'runtime.json');e=read(out/'environment-after.json')
    before=read(out/'environment-before.json')
    fields=('python','torch','torch_git','hip','device','arch','torch_config','precision','tunable','dtk_version_files')
    if any(before.get(k)!=e.get(k) for k in fields):raise ValueError('Environment changed within worker')
    env={k:v for k,v in e['env'].items() if k!='PROGEN_GRAPH_VARIANT'}
    return dict(environment={k:e.get(k) for k in fields},env=env,libraries=e.get('loaded_libraries'),
                native=runtime['native'],assets=runtime['assets'],tokenizer=runtime['tokenizer_sha256'],
                model_source=runtime['model_source_sha256'])

def times(out,cases):
    paths=list((out/'raw').glob('*/result.json'))
    if len(paths)!=1:raise ValueError('Expected one exact raw benchmark')
    result=read(paths[0]);records=read(out/'outputs.json')
    if result.get('git_commit')!=read(out/'identity.json')['head']:raise ValueError('Benchmark source commit differs')
    if result['status']!='completed' or result['warmup_per_load']!=3 or result['repeat_per_load']!=5:raise ValueError('Incomplete benchmark')
    if [r['load_id'] for r in result['loads']]!=[c['id'] for c in cases] or len(records)!=9*len(cases):raise ValueError('Incomplete loads')
    output={}
    for i,(load,case) in enumerate(zip(result['loads'],cases)):
        rows=records[i*9:(i+1)*9]
        if [r['phase'] for r in rows]!=['reference']+['warmup']*3+['measured']*5:raise ValueError('Wrong benchmark phases')
        if len(load['runs'])!=5 or len(load['warmups'])!=3:raise ValueError('Wrong sample count')
        base=rows[1]['diagnostics']
        for row in rows[1:]:
            d=row['diagnostics'];check_progress(d,'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])
            if d['capture_count']!=base['capture_count'] or d['kv_pointers']!=base['kv_pointers']:raise ValueError('Measured recapture/reallocation')
        for row,sample in zip(rows[4:],load['runs']):
            if row['outputs']!=case['reference_outputs'] or sample['same']!=sample['total'] or sample['total']!=case['batch_size']*case['new_tokens']:
                raise ValueError('NUMERICAL_FAILURE: saved benchmark tokens')
        output[case['id']]=[r['time_s'] for r in load['runs']]
    return output

def review(out,verify=True):
    if verify:
        manifest=read(out/'evidence-sha256.json')
        actual={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p!=out/'evidence-sha256.json'}
        if manifest!=actual:raise ValueError('Evidence manifest mismatch')
    config=read(out/'config.json')
    if config['policy']!=CONFIG:raise ValueError('Frozen policy differs')
    if config['phase']=='four':
        prior=review(out/'prior-abba')
        wanted='REVIVAL_PERFORMANCE_CANDIDATE' if config['variants'][0].startswith('revive_') else 'REMOVE_BETTER'
        if prior['phase']!='abba' or not all(r['decision']==wanted for r in prior['variants'][config['variants'][0]]['loads'].values()):
            raise ValueError('Missing positive ABBA gate')
        if environment_key(out/'tokens-control')!=environment_key(out/'prior-abba/tokens-control'):
            raise ValueError('Prior ABBA environment differs')
    if config['variants']!=[v for v in VARIANTS if v in config['variants']] or not config['variants']:
        raise ValueError('Candidate order/selection differs')
    if 'revive_double_add' in config['variants'] and len(config['variants'])!=1:
        raise ValueError('Double Add was combined with ablations')
    before=read(out/'identity.json')
    if before!=read(out/'identity-after.json'):raise ValueError('Source identity changed')
    cases=read(out/'cases.json')['loads'];gate(out/'tokens-control',cases)
    if read(out/'tokens-control/identity.json')!=before:raise ValueError('Control source identity differs')
    processes=read(out/'processes.json')
    names=[p['name'] for p in processes]
    if names[:1]!=['tokens-control'] or processes[0]['exit_code']!=0:raise ValueError('Control worker did not pass')
    token_names=[n for n in names if n.startswith('tokens-')]
    if token_names!=['tokens-control']+['tokens-'+v for v in config['variants']]:raise ValueError('Candidate gate order differs')
    benches=[i for i,n in enumerate(names) if not n.startswith('tokens-')]
    if benches and min(benches)<len(token_names):raise ValueError('Performance ran before all candidate gates')
    control_extra=read(out/'tokens-control/lifecycle.json')
    reference=environment_key(out/'tokens-control');statuses=read(out/'status.json')
    reports={}
    for variant in config['variants']:
        state=statuses[variant]
        if state['status']!='COMPLETED':
            reports[variant]=state;continue
        expected_names=['tokens-'+variant]+[variant+'-'+s for s in (ORDER if config['phase']!='screen' else ['A1','B1'])]
        workers=[p for p in processes if p['name'] in expected_names]
        if [p['name'] for p in workers]!=expected_names or any(p['exit_code']!=0 for p in workers):
            raise ValueError('Incomplete successful process evidence')
        gate(out/('tokens-'+variant),cases)
        if [r['outputs'] for r in read(out/('tokens-'+variant)/'lifecycle.json')]!=[r['outputs'] for r in control_extra]:raise ValueError('Lifecycle mismatch')
        selected=cases if config['phase']=='four' else cases[:2]
        stages=ORDER if config['phase']!='screen' else ['A1','B1']
        values={c['id']:{} for c in selected}
        for name in ['tokens-'+variant]+[variant+'-'+s for s in stages]:
            path=out/name
            if read(path/'identity.json')!=before or environment_key(path)!=reference:raise ValueError('Source/environment/assets mismatch: '+name)
            runtime=read(path/'runtime.json')
            expected='control' if name.endswith(('-A1','-A2')) else variant
            if runtime['variant']!=expected:raise ValueError('Variant identity mismatch')
            if name.startswith('tokens-'):continue
            for load,xs in times(path,selected).items():values[load][name[-2:]]=xs
        reports[variant]=dict(status='COMPLETED',loads={load:(classify(rows,variant.startswith('revive_')) if config['phase']!='screen' else
            screen(rows)) for load,rows in values.items()})
    return dict(phase=config['phase'],variants=reports,merge='NOT_DONE',official_score='NOT_COMPUTABLE')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);args=p.parse_args()
    try:print(json.dumps(review(args.out),indent=2,ensure_ascii=False))
    except Exception as exc:print(json.dumps(dict(decision='INCONCLUSIVE',error=str(exc))));sys.exit(1)
