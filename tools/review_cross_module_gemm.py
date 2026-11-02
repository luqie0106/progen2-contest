#!/usr/bin/env python3
"""Read only this explicit local/tokens/A/B session; no inference or stale-result search."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from mlp_native_common import sha


def read(folder, name):
    return json.loads((folder/name).read_text())


def review(session):
    gate = session/'local'
    identity = read(gate, 'identity.json')
    state = read(gate, 'status.json')
    if state.get('passed') is not True or state.get('mode') != 'local':
        raise ValueError('Local numerical gate failed or incomplete')
    rows = read(gate, 'local-results.json')
    expected = {(load, offset, layer) for load in ('load1_b1_l32_g256', 'load2_b8_l32_g256')
                for offset in (0,127,254) for layer in range(27)}
    if len(rows) != len(expected) or {(r['load'],r['offset'],r['layer']) for r in rows} != expected:
        raise ValueError('Incomplete actual-input coverage')
    for row in rows:
        if (row['same_tensor_object'] is not True or sha(gate/row['raw']) != row['sha256']
                or set(row['checks']) != {'qkv','fc_in','mlp'}
                or not all(c['passed'] and c['finite'] for c in row['checks'].values())):
            raise ValueError('Invalid numerical evidence')
    from cross_module_gemm_worker import require_tokens
    require_tokens(session/'tokens', identity)
    sides = {}
    for side in ('A','B'):
        folder = session/side
        if read(folder, 'identity.json') != identity:
            raise ValueError('Commit/source identity differs')
        status = read(folder, 'status.json')
        if not status.get('passed') or status.get('side') != side:
            raise ValueError('Screen failed/incomplete')
        paths = list((folder/'benchmark').glob('*/result.json'))
        if len(paths) != 1:
            raise ValueError('Expected exactly one Benchmark output in explicit side folder')
        result = json.loads(paths[0].read_text())
        if result['status'] != 'completed' or result['git_commit'] != identity['commit']:
            raise ValueError('Benchmark incomplete or identity differs')
        if (result['warmup_per_load'],result['repeat_per_load']) != (1,2):
            raise ValueError('Unexpected screen policy')
        sides[side] = result
        diag = read(folder,'diagnostics.json')
        captures = [d for d in diag if d['kind']=='capture']
        requests = [d for d in diag if d['kind']=='request']
        if len(captures)!=2 or len(requests)!=6:
            raise ValueError('Incomplete Graph diagnostics')
        for d in captures:
            if side=='B' and d['calls'] != dict(joined=108,tail=108,old_qkv=0,old_mlp=0):
                raise ValueError('Joined Graph construction not proved')
        for d in requests:
            if d['diagnostics']['replay_calls'] != 255 or not d['diagnostics']['graph_present']:
                raise ValueError('Expected 255 real Graph replay calls')
    aenv,benv=(read(session/s,'environment.json') for s in ('A','B'))
    for key in ('torch','hip','arch','precision','tunable','triton','loaded_libraries'):
        if aenv.get(key) != benv.get(key):
            raise ValueError('Environment differs: '+key)
    results=[]
    for a,b in zip(sides['A']['loads'],sides['B']['loads']):
        if a['load_id'] != b['load_id'] or len(a['runs'])!=2 or len(b['runs'])!=2:
            raise ValueError('Load/sample mismatch')
        for sample in a['runs']+b['runs']:
            if not sample['exact_match'] or sample['same'] != sample['total']:
                raise ValueError('Token mismatch')
        aa,bb=([x['time_s'] for x in row['runs']] for row in (a,b))
        if any(not 0<t<float('inf') for t in aa+bb):
            raise ValueError('Nonfinite/nonpositive time')
        reduction=100*(1-statistics.mean(bb)/statistics.mean(aa))
        results.append(dict(load=a['load_id'],A_seconds=aa,B_seconds=bb,
                            reduction_percent=reduction,
                            clear_signal=reduction>=1 and max(bb)<min(aa)))
    if {r['load'] for r in results} != {'load1_b1_l32_g256','load2_b8_l32_g256'}:
        raise ValueError('Missing requested workloads')
    signal=all(r['clear_signal'] for r in results)
    return dict(decision='GO_FOR_ABBA' if signal else 'NO_GO',
                identity=identity,local_numerical_pass=True,screen_token_pass=True,
                full_four_load_token_pass=True,formal_abba_pass=False,loads=results,
                policy='Screen only: >=1% mean reduction and separated 2 samples on BOTH loads; not statistical acceptance',
                gemm_device_time='UNAVAILABLE', merge='NOT_DONE')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('session',type=Path);args=p.parse_args()
    try:
        report=review(args.session)
    except Exception as exc:
        print(json.dumps(dict(decision='BLOCKED',error=str(exc)),indent=2));sys.exit(1)
    print(json.dumps(report,indent=2))
