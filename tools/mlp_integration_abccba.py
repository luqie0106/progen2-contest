#!/usr/bin/env python3
"""One frozen three-entry full-token gate and A/B/C/C/B/A benchmark session."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics as S
import subprocess
import sys
import traceback

from mlp_native_common import ROOT, git, sha, sources, write
from mlp_dispatch_abba_common import verify_manifest
from mlp_dispatch_tokens_common import validate_cases, compare_tokens

INTEGRATION = '6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56'
CANDIDATE = 'b526f9b50392413724114892d0868e5da9cd48c7'
ENTRIES = dict(A='baseline', B='qk_joint_rope', C='mlp_block_dispatch')
ORDER = ['A1', 'B1', 'C1', 'C2', 'B2', 'A2']
CONFIG = dict(entries=ENTRIES, order=ORDER, integration=INTEGRATION, candidate=CANDIDATE,
              seed=20261101, warmup=3, repeat=5, full_token_gate=['A','B','C'],
              decision='C vs B: both mirrored process means faster and max(C)<min(B) in every load',
              automatic_retry=False, automatic_merge=False, profiler=False)


def read(root, name):
    return json.loads((root/name).read_text())


def identity():
    return dict(head=git('rev-parse','HEAD'), branch=git('branch','--show-current'),
                status=git('status','--porcelain'), sources=sources())


def preflight(before):
    from run_mlp_block_dispatch import validate_checkout
    from run_mlp_dispatch_tokens import verify_implementation
    if before['branch'] != 'exp/mlp-dispatch-integration':
        raise ValueError('Expected exp/mlp-dispatch-integration')
    # Reuse known server artifact exceptions without weakening the frozen runner.
    validate_checkout(dict(branch='feat/mlp-block-dispatch', worktree=before['status']))
    for commit in (INTEGRATION, CANDIDATE):
        git('merge-base','--is-ancestor',commit,'HEAD')
    result = verify_implementation(before)
    if not result['matches_frozen_implementation']:
        raise ValueError('Frozen candidate implementation changed')
    # The optimized control is byte-identical to the pinned integration paths.
    prefixes = ('baseline/', 'qk_joint_rope/', 'qkv_fp32_optimized/', 'attention_rope_layout/',
                'attention_core/', 'rope_fp32_fused/', 'rope_fp32_fused_mlp/', 'rope_cache/',
                'rope_expanded/', 'mlp_fusion/', 'progen2/models/')
    for name, digest in before['sources'].items():
        if name.startswith(prefixes) or name in ('public_test.py','tools/benchmark_inference.py',
                                                'public_test_data/public_cases.json'):
            original = subprocess.check_output(['git','-C',str(ROOT),'show',INTEGRATION+':'+name])
            if hashlib.sha256(original).hexdigest() != digest:
                raise ValueError('Integration control changed: '+name)
    return result


def worker(out, side, mode):
    sys.path.insert(0,str(ROOT))
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    seed(torch)
    before = environment(torch)
    require_runtime(torch,before)
    write(out/'environment-before.json',before)
    cases = read(out.parent,'cases.json')['loads']
    original_load, original_validate = contest.load_solution, contest.validate_outputs
    records = []

    def load(*args, **kwargs):
        solution = original_load(*args,**kwargs)
        blocks = list(solution.model.transformer.h)
        if len(blocks)!=27 or solution.model.training or any(p.dtype!=torch.float32 for p in solution.model.parameters()):
            raise ValueError('Expected 27 eval FP32 blocks')
        if any(hasattr(b,'_mlp_decode') != (side=='C') for b in blocks):
            raise ValueError('Actual MLP dispatch installation differs')
        runtime = dict(entry=ENTRIES[side], metadata=solution.metadata,
                       assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                               if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                       tokenizer_sha256=sha(solution.tokenizer_path))
        if side in ('B','C'):
            from qk_joint_rope_worker import identity as optimized_identity
            runtime['optimized'] = optimized_identity(solution,'qk_joint_rope')
        if side=='C':
            from mlp_native.runtime import load_native
            native=load_native()
            runtime['native']=dict(library=native.library(),sha256=sha(native.library()),version=native.version())
            for block in blocks:
                cells=dict(zip(block._mlp_decode.__code__.co_freevars,
                               (c.cell_contents for c in block._mlp_decode.__closure__)))
                for role in ('fc_in','fc_out'):
                    method=cells[role]
                    if method.__name__!='forward' or type(method.__self__).__name__!='LinearPlan':
                        raise ValueError('Expected frozen native LinearPlan.forward')
        write(out/'runtime.json',runtime)
        return solution

    def validate(value,batch,tokens):
        value=original_validate(value,batch,tokens)
        if mode=='bench':
            index=len(records); case=cases[index//9]; slot=index%9
            phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
            row=dict(load=case['id'],phase=phase,outputs=value)
            if phase=='measured':
                row['comparison']=compare_tokens(case,value,case['reference_outputs'])
            records.append(row);write(out/'outputs.json',records)
            if phase=='measured' and row['comparison']['same']!=row['comparison']['total']:
                raise ValueError('NUMERICAL_FAILURE: full sequence differs')
        return value

    contest.load_solution,contest.validate_outputs=load,validate
    try:
        if mode=='tokens':
            solution=load(ROOT/ENTRIES[side],ROOT/'progen2/checkpoints/progen2-medium',
                          ROOT/'progen2/tokenizer.json','cuda:0')
            for case in cases:
                solution.reset()
                value=original_validate(solution.generate(case['prefixes'],case['new_tokens']),
                                        case['batch_size'],case['new_tokens'])
                row=dict(load=case['id'],outputs=value,comparison=compare_tokens(case,value,case['reference_outputs']))
                records.append(row);write(out/'outputs.json',records)
                if row['comparison']['same']!=row['comparison']['total']:
                    raise ValueError('NUMERICAL_FAILURE: full sequence differs')
        else:
            sys.argv=['benchmark_inference.py','--submission',ENTRIES[side],'--device','cuda:0',
                      '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(out/'raw')]
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
            if len(records)!=36:raise ValueError('Incomplete benchmark validation records')
    finally:
        contest.load_solution,contest.validate_outputs=original_load,original_validate
        write(out/'environment-after.json',environment(torch))


def summary(times):
    rows=[]
    for load,stages in times.items():
        if set(stages)!=set(ORDER) or any(len(xs)!=5 or any(not math.isfinite(x) or x<=0 for x in xs) for xs in stages.values()):
            raise ValueError('Incomplete/nonfinite timing samples')
        values={s:stages[s+'1']+stages[s+'2'] for s in ENTRIES}
        means={s:S.mean(xs) for s,xs in values.items()}
        pairs=[S.mean(stages['C'+i])-S.mean(stages['B'+i]) for i in ('1','2')]
        rows.append(dict(load=load,means_s=means,times=stages,
                         C_vs_B_reduction_percent=100*(1-means['C']/means['B']),
                         B_vs_A_reduction_percent=100*(1-means['B']/means['A']),
                         C_vs_A_reduction_percent=100*(1-means['C']/means['A']),
                         paired_C_minus_B_s=pairs,separated=max(values['C'])<min(values['B'])))
    if len(rows)!=4:raise ValueError('Need four loads')
    totals={s:sum(r['means_s'][s] for r in rows) for s in ENTRIES}
    decision=('NO_MEASURABLE_GAIN' if totals['C']>=totals['B'] else 'PERFORMANCE_CANDIDATE'
              if all(r['separated'] and all(x<0 for x in r['paired_C_minus_B_s']) for r in rows) else 'INCONCLUSIVE')
    return dict(decision=decision,loads=rows,sum_means_s=totals,
                C_vs_B_reduction_percent=100*(1-totals['C']/totals['B']),
                B_vs_A_reduction_percent=100*(1-totals['B']/totals['A']),
                C_vs_A_reduction_percent=100*(1-totals['C']/totals['A']))


def review(out, hashes=True):
    if hashes:verify_manifest(out)
    if read(out,'config.json')!=CONFIG:raise ValueError('Protocol differs')
    if read(out,'identity.json')!=read(out,'identity-after.json'):raise ValueError('Checkout changed')
    cases=read(out,'cases.json')['loads'];validate_cases(cases)
    processes=read(out,'processes.json')
    expected=['tokens-'+s for s in ENTRIES]+ORDER
    if [r['stage'] for r in processes]!=expected or any(r.get('exit_code')!=0 for r in processes):
        raise ValueError('Incomplete/reordered/failed processes')
    times={str(c['id']):{} for c in cases}; common=None; assets=None; native=None
    for stage in expected:
        root=out/stage
        env=read(root,'environment-after.json')
        # Libraries may first load during generation; compare all post-run snapshots.
        if common is None:common=env
        if env!=common:raise ValueError('Runtime environment changed: '+stage)
        runtime=read(root,'runtime.json')
        asset=(runtime['assets'],runtime['tokenizer_sha256'])
        if assets is None:assets=asset
        if assets!=asset:raise ValueError('Model/tokenizer assets differ')
        side=stage[-1] if stage.startswith('tokens-') else stage[0]
        if runtime['entry']!=ENTRIES[side]:raise ValueError('Entry differs')
        if side=='C':
            if native is None:native=runtime['native']
            if native!=runtime['native']:raise ValueError('Native library changed')
        records=read(root,'outputs.json')
        selected=records if stage.startswith('tokens-') else [r for r in records if r['phase']=='measured']
        count=1 if stage.startswith('tokens-') else 5
        if len(selected)!=4*count:raise ValueError('Incomplete output coverage')
        for i,case in enumerate(cases):
            for row in selected[i*count:(i+1)*count]:
                if row['load']!=case['id']:raise ValueError('Wrong output load')
                comparison=compare_tokens(case,row['outputs'],case['reference_outputs'])
                if comparison['same']!=comparison['total']:raise ValueError('NUMERICAL_FAILURE')
        if stage.startswith('tokens-'):continue
        files=list((root/'raw').glob('*/result.json'))
        if len(files)!=1:raise ValueError('Need exactly one raw benchmark')
        raw=json.loads(files[0].read_text())
        if raw['status']!='completed' or raw['warmup_per_load']!=3 or raw['repeat_per_load']!=5:
            raise ValueError('Incomplete benchmark')
        if [r['load_id'] for r in raw['loads']]!=list(times):raise ValueError('Wrong benchmark loads')
        for row in raw['loads']:
            if any(r['same']!=r['total'] or not r['exact_match'] for r in row['runs']):
                raise ValueError('NUMERICAL_FAILURE')
            times[row['load_id']][stage]=[r['time_s'] for r in row['runs']]
    return dict(summary(times),full_tokens='PASS',merge='NOT_DONE',rule=CONFIG['decision'])


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    before=identity();write(out/'identity.json',before);write(out/'config.json',CONFIG)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    processes=[];write(out/'processes.json',processes)
    try:
        write(out/'implementation.json',preflight(before))
        validate_cases(read(out,'cases.json')['loads'])
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(CONFIG['seed']))
        for stage in ['tokens-'+s for s in ENTRIES]+ORDER:
            if identity()!=before:raise ValueError('Checkout changed')
            target=out/stage;target.mkdir()
            side=stage[-1] if stage.startswith('tokens-') else stage[0]
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--out',str(target),
                     '--side',side,'--mode','tokens' if stage.startswith('tokens-') else 'bench']
            item=dict(stage=stage,argv=command);processes.append(item);write(out/'processes.json',processes)
            print('START',stage,'log='+str(out/(stage+'.log')),flush=True)
            with (out/(stage+'.log')).open('x') as log:
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            item['exit_code']=result.returncode;write(out/'processes.json',processes)
            print('FINISH',stage,'exit='+str(result.returncode),flush=True)
            if result.returncode:
                failure=read(target,'failure.json') if (target/'failure.json').exists() else {}
                raise RuntimeError('Worker failed; preserve evidence, no retry: '+stage+' '+failure.get('error',''))
        write(out/'identity-after.json',identity())
        report=review(out,False)
    except Exception as exc:
        report=dict(decision='NUMERICAL_FAILURE' if 'NUMERICAL_FAILURE' in str(exc) else 'INCONCLUSIVE',
                    error=str(exc),traceback=traceback.format_exc(),merge='NOT_DONE')
        traceback.print_exc()
    write(out/'identity-after.json',identity());write(out/'report.json',report)
    write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print('EXACT_RUN='+str(out),flush=True);print(json.dumps(report,indent=2),flush=True)
    return 0 if report['decision'] in ('PERFORMANCE_CANDIDATE','NO_MEASURABLE_GAIN') else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','worker','review'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--side',choices=ENTRIES);p.add_argument('--mode',choices=('tokens','bench'))
    args=p.parse_args();out=args.out.resolve()
    if args.action=='run':return run(out)
    if args.action=='review':print(json.dumps(review(out),indent=2));return 0
    if args.side is None or args.mode is None:p.error('worker requires --side and --mode')
    try:worker(out,args.side,args.mode)
    except Exception as exc:
        write(out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':sys.exit(main())
