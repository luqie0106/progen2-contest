"""Audit paired M8 raw samples and trace launch correlation, offline only."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean,median


def audit(root):
    read=lambda p:json.loads(p.read_text())
    timing,trace=read(root/'timing/result.json'),read(root/'trace/result.json')
    if any(r['status']!='completed_micro_only' or r['git_status'] or r['create_status'] or r['destroy_status'] for r in (timing,trace)):
        raise ValueError('Failed/dirty capture')
    if timing['commit']!=trace['commit'] or timing['binary_sha256']!=trace['binary_sha256']:
        raise ValueError('Timing/trace identity mismatch')
    if any(not x['finite'] or not x['bitwise'] for r in (timing,trace) for x in r['numerical']):
        raise ValueError('Fresh numerical check failed')
    keys={tuple(r['key']) for r in timing['raw']}
    indices=[None]+timing['candidates']
    expected={(key,repeat,index,arm) for key in keys for repeat in range(12)
              for index in indices for arm in ('default','candidate')}
    actual={(tuple(r['key']),r['repeat'],r['index'],r['arm']) for r in timing['raw']}
    if len(keys)!=3 or actual!=expected or len(timing['raw'])!=len(expected):
        raise ValueError('Missing or duplicate paired samples')
    pairs=defaultdict(dict)
    for r in timing['raw']:
        if any(not math.isfinite(r[m]) or r[m]<0 for m in ('host_us','wall_us','event_us')):
            raise ValueError('Invalid timing sample')
        pairs[(r['index'],tuple(r['key']),r['repeat'])][r['arm']]=r
    result=dict(commit=timing['commit'],pair_count=len(pairs),fresh_numerical_flags=sum(len(r['numerical']) for r in (timing,trace)),
                summaries=[],traces=[],conclusion='NEED MORE EVIDENCE',model_ab=False)
    for index in indices:
        rows=[r for r in timing['raw'] if r['index']==index]
        block=[mean(pair['default']['wall_us']-pair['candidate']['wall_us']
                    for (idx,key,rep),pair in pairs.items() if idx==index and rep==repeat) for repeat in range(12)]
        rng=random.Random(20261101)
        boot=sorted(mean(rng.choices(block,k=12)) for _ in range(10000))
        layers=[]
        for key in sorted(keys):
            delta=[pairs[(index,key,r)]['default']['wall_us']-pairs[(index,key,r)]['candidate']['wall_us'] for r in range(12)]
            layers.append(dict(key=list(key),wall_gain_us=delta,mean_gain_us=mean(delta),positive_pairs=sum(v>0 for v in delta)))
        result['summaries'].append(dict(index=index,layers=layers,mean_wall_gain_us=mean(block),
            diagnostic_repeat_block_bootstrap_95_us=[boot[249],boot[9749]],
            medians={arm:{metric:median(r[metric] for r in rows if r['arm']==arm) for metric in ('host_us','wall_us','event_us')}
                     for arm in ('default','candidate')}))
    for path in sorted((root/'trace').glob('layer_*.json')):
        events=read(path)['traceEvents']
        scopes=[e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('M8::')]
        kernels=[e for e in events if e.get('cat')=='kernel']
        rows=[]
        for kernel in kernels:
            args=kernel['args']
            launches=[e for e in events if e.get('cat')=='cuda_runtime' and 'Launch' in e['name']
                      and e.get('args',{}).get('correlation')==args['correlation']]
            if len(launches)!=1:raise ValueError('Missing/ambiguous runtime correlation')
            launch=launches[0]
            if launch['args'].get('External id')!=args.get('External id'):
                raise ValueError('Runtime/kernel external ID mismatch')
            parents=[s for s in scopes if (s['pid'],s['tid'])==(launch['pid'],launch['tid'])
                     and s['ts']<=launch['ts'] and launch['ts']+launch['dur']<=s['ts']+s['dur']+.01]
            if len(parents)!=1:raise ValueError('Launch lacks unique enclosing CPU scope')
            rows.append(dict(scope=parents[0]['name'],kernel=kernel['name'],gpu_us=kernel['dur'],
                             correlation=args['correlation'],external_id=args['External id'],
                             launch_us=launch['dur'],grid=launch['args'].get('grid'),block=launch['args'].get('block')))
        if len(rows)!=len(indices) or len({r['scope'] for r in rows})!=len(indices):
            raise ValueError('Incomplete isolated kernel scopes')
        result['traces'].append(dict(file=path.name,kernels=rows))
    names={r['kernel'] for trace in result['traces'] for r in trace['kernels']}
    result['unique_kernel_symbols']=len(names)
    result['bootstrap_note']='10000 draws of 12 repeat-index blocks (all 3 fixed layers per block), seed=20261101; diagnostic within one session, unadjusted for 8 candidates; not model/cross-session CI'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.run)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(pairs=result['pair_count'],kernel_symbols=result['unique_kernel_symbols'],conclusion=result['conclusion'])))
