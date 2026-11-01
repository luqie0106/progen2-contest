#!/usr/bin/env python3
"""Recompute full-token verdict from saved outputs and observed routes; CPU only."""
import argparse
import json
from pathlib import Path

from mlp_native_common import sha
from mlp_dispatch_tokens_common import compare_tokens, validate_cases, verify_routes, SEED, ENTRIES
from run_mlp_block_dispatch import validate_checkout


def review(root,verify_hashes=True):
    errors=[];rows=[];first=None;replay_differences=[]
    def read(name): return json.loads((root/name).read_text())
    try:
        if verify_hashes:
            manifest=read('evidence-sha256.json')
            actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='evidence-sha256.json'}
            if set(manifest)!=actual: raise ValueError('Evidence file coverage differs')
            for name,digest in manifest.items():
                if Path(name).is_absolute() or '..' in Path(name).parts or sha(root/name)!=digest:
                    raise ValueError('Evidence hash mismatch: '+name)
        before=read('identity.json');validate_checkout(before)
        if read('identity-after.json')!=before: raise ValueError('Checkout changed during run')
        provenance=read('implementation.json')
        if not provenance['matches_frozen_implementation']: raise ValueError('Candidate implementation changed')
        cases=read('cases.json')['loads'];validate_cases(cases)
        if sha(root/'cases.json')!=before['sources']['public_test_data/public_cases.json']:
            raise ValueError('Inputs do not match recorded tracked source')
        runtimes={s:read(s+'/runtime.json') for s in ('A','C')}
        for field in ('model_config','model_source_sha256','tokenizer_sha256','assets',
                      'parameter_schema','attention_code','generate_code','reset_code',
                      'deterministic_algorithms','seed','decode','parameter_count'):
            if runtimes['A'][field]!=runtimes['C'][field]: errors.append('A/C runtime differs: '+field)
        allowed={'team_name','mlp_block_dispatch','mlp_dispatch_precision','mlp_dispatch_solutions'}
        metadata={s:{k:v for k,v in r['metadata'].items() if k not in allowed} for s,r in runtimes.items()}
        if metadata['A']!=metadata['C']: errors.append('Unexpected A/C metadata difference')
        for side in ('A','C'):
            if runtimes[side]['entry']!=ENTRIES[side]: errors.append('Incorrect runtime entry: '+side)
        if runtimes['C']['metadata'].get('mlp_block_dispatch')!=27: errors.append('Candidate installation count differs')
        if runtimes['A']['seed']!=SEED: errors.append('Incorrect seed')
        for side in ('A','C'):
            for stage in ('before','after'):
                env=read(side+'/environment-'+stage+'.json')
                if env['precision']!={'allow_tf32':False,'matmul_precision':'highest'} or env['tunable'].get('enabled') or env['tunable'].get('tuning'):
                    errors.append(side+' precision/TunableOp differs')
                for field in ('torch','hip','arch','precision','device','blas_preference',
                              'torch_git','torch_config','dtk_root','dtk_version_files'):
                    if env[field]!=read('A/environment-before.json')[field]: errors.append('Environment differs: '+side+'/'+stage+'/'+field)
        if read('A/environment-after.json')['loaded_libraries']!=read('C/environment-after.json')['loaded_libraries']:
            errors.append('Loaded BLAS/HIP library paths/hashes differ after generation')
        inputs={s:read(s+'/inputs.json') for s in ('A','C')}
        if inputs['A']!=inputs['C']: errors.append('Actual encoded A/C inputs differ')
        if len(inputs['A'])!=4: raise ValueError('Incomplete actual input records')
        for case,item in zip(cases,inputs['A']):
            if (item['load']!=case['id'] or item['prefixes']!=case['prefixes'] or item['seed']!=SEED
                    or item['max_new_tokens']!=case['new_tokens']
                    or len(item['encoded_prefixes'])!=case['batch_size']
                    or any(len(seq)!=case['prefix_tokens'] for seq in item['encoded_prefixes'])):
                raise ValueError('Actual input/seed/generation parameters differ from formal case')
        maps={s:read(s+'/token-map.json') for s in ('A','C')}
        if maps['A']!=maps['C'] or len(maps['A'])!=20 or len(set(maps['A'].values()))!=20:
            raise ValueError('A/C token maps differ or are incomplete')
        outs={s:read(s+'/outputs.json') for s in ('A','C')}
        for side in outs:
            if [r['load'] for r in outs[side]]!=[c['id'] for c in cases]:
                raise ValueError('Incomplete or reordered full outputs: '+side)
        for index,case in enumerate(cases):
            a,c=outs['A'][index],outs['C'][index]
            for side,item in (('A',a),('C',c)):
                if item['token_ids']!=[[maps[side][x] for x in seq] for seq in item['outputs']]:
                    raise ValueError('Token IDs differ from original output strings')
            result=compare_tokens(case,a['token_ids'],c['token_ids'])
            for diff in result['differences']:
                diff.update(A_letter=a['outputs'][diff['sample']][diff['position']],
                            C_letter=c['outputs'][diff['sample']][diff['position']])
            result['first_difference']=result['differences'][0] if result['differences'] else None
            if first is None: first=result['first_difference']
            reference=[[maps['A'][x] for x in seq] for seq in case['reference_outputs']]
            result['A_vs_public']=compare_tokens(case,a['token_ids'],reference)
            result['C_vs_public']=compare_tokens(case,c['token_ids'],reference)
            rows.append(result)
        for side in ('A','C'):
            if read(side+'/status.json')['status']!='COMPLETED': errors.append('Worker incomplete: '+side)
            routes=read(side+'/routes.json')
            if [r['load'] for r in routes]!=[c['id'] for c in cases]: raise ValueError('Incomplete route coverage: '+side)
            for index,(case,route) in enumerate(zip(cases,routes)):
                verify_routes(case,side,route['rows'])
                # Recompute observer-vs-original equality, do not trust saved flags.
                replay=[[maps[side][x] for x in seq] for seq in route['outputs']]
                compared=compare_tokens(case,outs[side][index]['token_ids'],replay)
                if compared['same']!=compared['total']:
                    errors.append('Observed replay differs: '+side+'/'+case['id'])
                    replay_differences.append(dict(side=side,**compared))
        if any(r['A_vs_public']['same']!=r['total'] for r in rows): errors.append('Control differs from official reference')
        if any(r['C_vs_public']['same']!=r['total'] for r in rows): errors.append('Candidate differs from official reference')
    except Exception as exc:
        errors.append(type(exc).__name__+': '+str(exc))
    same=sum(r['same'] for r in rows);total=sum(r['total'] for r in rows)
    verdict='TOKEN_FAILURE' if any(r['same']!=r['total'] for r in rows) else ('INCONCLUSIVE' if errors or len(rows)!=4 else 'TOKEN_PASS')
    return dict(verdict=verdict,allow_gate2=verdict=='TOKEN_PASS',same=same,total=total,
                consistency_rate=same/total if total else None,complete_four_loads=len(rows)==4,
                first_difference=first,loads=rows,errors=errors,replay_differences=replay_differences,
                gate2='NOT_RUN',benchmark='NOT_RUN',profiler='NOT_RUN')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    report=review(parser.parse_args().directory)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    raise SystemExit(0 if report['verdict']=='TOKEN_PASS' else 1)
