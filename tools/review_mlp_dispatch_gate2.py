#!/usr/bin/env python3
"""Read-only independent Gate2 evidence/statistics review; no model execution."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

from mlp_native_common import sha
from mlp_dispatch_gate2_common import CONFIG,TOKEN_SESSION,evaluate
from run_mlp_block_dispatch import validate_checkout
from review_mlp_block_dispatch import equal
from review_mlp_dispatch_tokens import review as token_review
from mlp_dispatch_tokens_common import validate_cases


def review(root):
    def read(name):return json.loads((root/name).read_text())
    status=read('status.json')
    if status['hardware']!='MEASURED' or status['verdict'] not in ('GATE2_PASS','GATE2_FAILURE'):
        raise ValueError('Incomplete Gate2: '+json.dumps(status))
    if read('config.json')!=CONFIG:raise ValueError('Frozen Gate2 policy differs')
    manifest=read('evidence-sha256.json')
    files={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=root/'evidence-sha256.json'}
    if set(manifest)!=files:raise ValueError('Evidence file coverage differs')
    for name,digest in manifest.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root/name)!=digest:
            raise ValueError('Evidence hash mismatch: '+name)
    identity=read('identity.json');validate_checkout(identity)
    if identity!=read('identity-after.json'):raise ValueError('Checkout changed during execution')
    prerequisite=token_review(root/'token-prerequisite'/TOKEN_SESSION)
    if prerequisite['verdict']!='TOKEN_PASS' or read('token-prerequisite-review.json')!=prerequisite:
        raise ValueError('Missing valid prior full Token acceptance')
    if not read('implementation.json')['matches_frozen_implementation']:
        raise ValueError('Frozen implementation changed')
    loads=read('cases.json')['loads']
    validate_cases(loads)
    prior=root/'token-prerequisite'/TOKEN_SESSION
    prior_runtime=json.loads((prior/'A/runtime.json').read_text())
    if sha(root/'cases.json')!=sha(prior/'cases.json'):raise ValueError('Formal inputs changed')
    model=read('model-runtime.json')
    if (model['config']!=prior_runtime['model_config'] or model['model_source_sha256']!=prior_runtime['model_source_sha256']
            or model['tokenizer_sha256']!=prior_runtime['tokenizer_sha256']
            or {Path(k).name:v for k,v in model['assets'].items()}!=prior_runtime['assets']):
        raise ValueError('Model identity differs from Token acceptance')
    prior_env=json.loads((prior/'A/environment-before.json').read_text())
    for stage in ('before','after'):
        env=read('environment-'+stage+'.json')
        if env['tunable'].get('enabled') or env['tunable'].get('tuning'):raise ValueError('TunableOp enabled')
        for key in ('torch','hip','arch','device','precision','blas_preference','dtk_root','dtk_version_files'):
            if env[key]!=prior_env[key]:raise ValueError('Runtime differs: '+key)
    installation=read('installation.json')
    if installation['blocks']!=27 or installation['parameter_sharing'] is not True or installation['all_numerical_before_timing'] is not True:
        raise ValueError('Candidate installation/numerical order differs')
    shapes={f'{c["id"]}:{layer}:{phase}':(layer,phase,c['batch_size']*(c['prefix_tokens'] if phase=='prefill' else 1))
            for c in loads for layer in CONFIG['layers'] for phase in ('prefill','decode')}
    keys={(k,s) for k in shapes for s in CONFIG['scopes']}
    numerical=read('numerical.json')
    if len(numerical)!=48 or {(r['case'],r['scope']) for r in numerical}!=keys:
        raise ValueError('Incomplete numerical cases')
    tensors=0
    def check(value):
        nonlocal tensors
        if isinstance(value,dict):
            if value.get('passed') is not True or value.get('finite') is not True or value.get('rtol')!=1e-4 or value.get('atol')!=1e-5:
                raise ValueError('Numerical tolerance/finite failure')
            tensors+=1
        elif isinstance(value,list):
            for item in value:check(item)
    for row in numerical:
        if set(row['checks'])!={'cross0','cross1','repeatA','repeatC'}:raise ValueError('Numerical comparisons incomplete')
        for v in row['checks'].values():check(v)
    if tensors!=384:raise ValueError('Incomplete tensor comparison coverage')
    routes=read('routes.json')
    if len(routes)!=48 or {(r['case'],r['side']) for r in routes}!={(k,s) for k in shapes for s in ('A','C')}:
        raise ValueError('Route coverage incomplete')
    for row in routes:
        layer,phase,m=shapes[row['case']]
        path='native' if row['side']=='C' and phase=='decode' else 'aten'
        if row['paths']!=[dict(role=role,path=path,M=m) for role in ('fc_in','fc_out')]:
            raise ValueError('Actual entrance mismatch')
    raw=defaultdict(list)
    for line in (root/'raw.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['leg']!=len(raw[row['case'],row['scope']]):raise ValueError('Timing leg sequence differs')
        raw[row['case'],row['scope']].append({k:row[k] for k in ('block','variant','wall_us','host_enqueue_us')})
    results=read('gate2-cases.json')
    if set(raw)!=keys or len(results)!=48 or {(r['case'],r['scope']) for r in results}!=keys:
        raise ValueError('Gate2/timing cases incomplete')
    for row in results:
        if (row['layer'],row['phase'],row['M'])!=shapes[row['case']]:raise ValueError('Layer/phase/M differs')
        computed=evaluate(row['phase'],raw[row['case'],row['scope']])
        if not equal(computed,{'passed':row['passed'],'comparison':row['comparison']}):
            raise ValueError('Paired statistics or verdict differs')
    verdict='GATE2_PASS' if all(r['passed'] for r in results) else 'GATE2_FAILURE'
    if verdict!=status['verdict']:raise ValueError('Final status differs from cases')
    return dict(verdict=verdict,allow_model_abba=verdict=='GATE2_PASS',cases=24,scopes=48,
                tensor_comparisons=tensors,timing_legs=sum(map(len,raw.values())),
                failed_scopes=[dict(case=r['case'],scope=r['scope']) for r in results if not r['passed']],
                benchmark='NOT_RUN',profiler='NOT_RUN')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    result=review(parser.parse_args().directory);print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['verdict']=='GATE2_PASS' else 1)
