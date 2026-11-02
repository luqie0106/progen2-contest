#!/usr/bin/env python3
"""Offline per-load public-test comparison; not ABBA or official contest points."""
import argparse
import json
import math
from pathlib import Path

SHAPES=[(1,32,256),(8,32,256),(4,32,512),(4,512,64)]
ENTRIES=('baseline','mlp_block_dispatch','external_v4')


def review(root):
    data={entry:json.loads((root/(entry+'.json')).read_text()) for entry in ENTRIES}
    runtime=None
    for entry,record in data.items():
        rows=record['loads']
        if [(r['batch_size'],r['prefix_tokens'],r['new_tokens']) for r in rows]!=SHAPES:
            raise ValueError('Incomplete/wrong workloads: '+entry)
        actual_runtime={k:record[k] for k in ('torch','hip','device')}
        if runtime is None:runtime=actual_runtime
        if actual_runtime!=runtime:raise ValueError('Runtime differs: '+entry)
        if Path(record['submission']).name!=entry:raise ValueError('Wrong entry: '+entry)
        for row in rows:
            if not math.isfinite(row['time_s']) or row['time_s']<=0:raise ValueError('Invalid timing')
            if row['total']!=row['batch_size']*row['new_tokens'] or row['same']!=row['total']:
                raise ValueError('NUMERICAL_FAILURE: '+entry+' '+row['load_id'])
    log=(root/'external_v4.log').read_text()
    graph=all(f'CUDA Graph captured: batch={b}, need={l+g}' in log for b,l,g in SHAPES)
    graph=graph and 'CUDA Graph unavailable' not in log
    loads=[]
    for a,b,c in zip(*(data[e]['loads'] for e in ENTRIES)):
        if len({r['load_id'] for r in (a,b,c)})!=1:raise ValueError('Load IDs differ')
        loads.append(dict(load=a['load_id'],time_s={e:r['time_s'] for e,r in zip(ENTRIES,(a,b,c))},
                          v4_speedup_vs_baseline=a['time_s']/c['time_s'],
                          v4_speedup_vs_current_combination=b['time_s']/c['time_s'],
                          same=c['same'],total=c['total']))
    return dict(status='PUBLIC_TOKEN_PASS_GRAPH_OBSERVED' if graph else 'PUBLIC_TOKEN_PASS_GRAPH_UNCONFIRMED',
                runtime=runtime,all_four_graph_captures_observed=graph,loads=loads,
                limitation='Single measured request per load/entry; no ABBA, bitwise-logit proof or official score',
                merge='NOT_DONE')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    args=parser.parse_args()
    print(json.dumps(review(args.session.resolve()),indent=2))
