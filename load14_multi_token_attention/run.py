"""Frozen four-load screen of one public request-shape strategy dispatcher."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from mlp_native_common import write
from run_storage import create_run_dir, set_run_permissions
from full_step_graph_common import check_progress
from tools.multi_token_full import check_metrics

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
MULTI = '2e4762538ee8b7390310075eb6ea754517dfb1c2'
ATTENTION = '87dabfd41edbd56728d142fbfe4ebe8a91a36a7f'
POLICY = dict(base=BASE, multi_token_source=MULTI, attention_source=ATTENTION,
              multi_token_requests=[[1,256],[4,64]], k=16, attention_batches=[1,4,8],
              screen=['A0','B0'], confirmation=['A1','B1','B2','A2'], warmup=3, repeat=5,
              rule='Load1/4 improve; Load2/3 regress <1%; four-load sum decreases; both modified-load mirrored pairs improve in confirmation',
              control='effective-length-attention-only', candidate='multi-K16-on-Load1/4 plus effective-length attention',
              lifecycle=[0,3,1,2,0], profiler=False, automatic_retry=False, automatic_merge=False)


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def check_diagnostic(row,case,entry):
    data=row['diagnostics']
    expected='multi-k16' if entry=='candidate' and (case['batch_size'],case['new_tokens']) in ((1,256),(4,64)) else 'single-graph'
    if data['route']!=expected:
        raise ValueError('Unexpected actual request route')
    if expected=='multi-k16':
        check_metrics(data['metrics'],case['batch_size'],case['prefix_tokens'],case['new_tokens'],16)
        if len(data['kv_pointers'])!=54 or len(set(data['kv_pointers']))!=54:
            raise ValueError('Unexpected multi-token KV storage')
    else:
        check_progress(data['graph'],'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])


def stage_check(folder,mode,entry,cases):
    records=read(folder/'outputs.json')
    if mode=='tokens':
        if len(records)!=4:
            raise ValueError('Incomplete full Token records')
        for row,case in zip(records,cases):
            if row['load']!=case['id'] or row['outputs']!=case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: full reference mismatch')
            check_diagnostic(row,case,entry)
        lifecycle=read(folder/'lifecycle.json')
        if len(lifecycle)!=5:
            raise ValueError('Incomplete mixed-route lifecycle')
        for row,index in zip(lifecycle,POLICY['lifecycle']):
            case=cases[index]
            if row['load']!=case['id'] or row['outputs']!=case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: mixed-route lifecycle mismatch')
            check_diagnostic(row,case,entry)
        return
    files=list((folder/'raw').glob('*/result.json'))
    if len(files)!=1:
        raise ValueError('Expected one raw benchmark result')
    raw=read(files[0])
    if raw['status']!='completed' or len(raw['loads'])!=4 or raw['warmup_per_load']!=3 or raw['repeat_per_load']!=5:
        raise ValueError('Incomplete four-load Benchmark')
    observations=read(folder/'compile-observations.json')
    if len(records)!=36 or len(observations)!=36:
        raise ValueError('Incomplete request/compiler records')
    for index,(load,case) in enumerate(zip(raw['loads'],cases)):
        if load['load_id']!=case['id'] or len(load['runs'])!=5:
            raise ValueError('Unexpected workload samples')
        for sample in load['runs']:
            if not sample['exact_match'] or sample['same']!=sample['total']:
                raise ValueError('NUMERICAL_FAILURE: measured Token mismatch')
            if not math.isfinite(sample['time_s']) or sample['time_s']<=0:
                raise ValueError('Invalid measured elapsed time')
        group=records[index*9:(index+1)*9]
        if [r['phase'] for r in group]!=['reference']+['warmup']*3+['measured']*5:
            raise ValueError('Unexpected validation order')
        for row in group[1:]:
            check_diagnostic(row,case,entry)
        if any(r['outputs']!=case['reference_outputs'] for r in group[4:]):
            raise ValueError('NUMERICAL_FAILURE: raw measured outputs differ')
        anchor=group[3]['diagnostics']
        for row in group[4:]:
            current=row['diagnostics']
            if current['route']=='multi-k16':
                if any(current[k]!=anchor[k] for k in ('kv_pointers','capture_count')):
                    raise ValueError('Measured multi-token KV allocation/recapture')
            elif any(current['graph'][k]!=anchor['graph'][k] for k in ('kv_pointers','capture_count')):
                raise ValueError('Measured single-step Graph allocation/recapture')
        counts=observations[index*9:(index+1)*9]
        if any(x!=counts[3] for x in counts[4:]):
            raise ValueError('Compilation during measured generation')
    compile_record=raw['compile_recording']
    measured=[x for x in compile_record['calls'] if x['phase']=='measured']
    if not compile_record['available'] or len(measured)!=20 or any(x['new_backend_invocations'] for x in measured):
        raise ValueError('Missing or nonzero measured compiler evidence')
    return raw


def summarize(raws,stages,modified_loads=(0,3),minimum_reduction=0,check_all_mirrors=False):
    rows=[]
    for index in range(4):
        samples={s:[r['time_s'] for r in raws[s]['loads'][index]['runs']] for s in stages}
        a=statistics.mean([x for s in stages if s.startswith('A') for x in samples[s]])
        b=statistics.mean([x for s in stages if s.startswith('B') for x in samples[s]])
        modified=index in modified_loads
        reduction=100*(1-b/a)
        passed=reduction>(minimum_reduction if modified else -1)
        if modified and stages==POLICY['confirmation']:
            passed=passed and all(statistics.mean(samples['B'+n])<statistics.mean(samples['A'+n]) for n in ('1','2'))
        if check_all_mirrors and not modified and stages==POLICY['confirmation']:
            passed=passed and all(statistics.mean(samples['B'+n])<1.01*statistics.mean(samples['A'+n]) for n in ('1','2'))
        rows.append(dict(load=raws[stages[0]]['loads'][index]['load_id'],modified=modified,
                         control_s=a,candidate_s=b,reduction_pct=reduction,samples_s=samples,passed=passed))
    a=sum(r['control_s'] for r in rows)
    b=sum(r['candidate_s'] for r in rows)
    return dict(positive=all(r['passed'] for r in rows) and b<a,loads=rows,
                control_total_s=a,candidate_total_s=b,total_reduction_pct=100*(1-b/a),
                equal_weight_mean_speedup_pct=statistics.mean(100*(r['control_s']/r['candidate_s']-1) for r in rows))


def experiment(run):
    head=git('rev-parse','HEAD')
    controls=['submission','long_kv_attention','attention_cap288','joined_inductor_dataflow_tail',
              'joined_gemm_inductor','graph_dataflow_compiled_tail','graph_dataflow_fusion',
              'compiled_decode_tail','cross_module_gemm','full_step_graph','mlp_native','mlp_block_dispatch',
              'mlp_native_decode_only/core.py','progen2/models','public_test.py','tools/benchmark_inference.py',
              'tools/bench_joined_gemm_inductor.py']
    sources=git('ls-files','load14_multi_token_attention','cap288_effective_length','multi_token_verification',
                'tools/multi_token_full.py',*controls).splitlines()
    write(run/'identity.json',dict(head=head,branch=git('branch','--show-current'),base=BASE,
          multi_token_source=MULTI,attention_source=ATTENTION,status=git('status','--porcelain'),
          sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources
                   if (ROOT/p).is_file() and (ROOT/p).suffix in ('.py','.cpp')}))
    write(run/'policy.json',POLICY)
    if git('branch','--show-current')!='exp/load14-multi-token-attention' or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Expected clean Load1/4 combination branch')
    for ancestor in (BASE,MULTI,ATTENTION):
        subprocess.run(['git','merge-base','--is-ancestor',ancestor,head],cwd=ROOT,check=True)
    for reference,paths in ((BASE,controls),(MULTI,['multi_token_verification']),(ATTENTION,['cap288_effective_length'])):
        subprocess.run(['git','diff','--quiet',reference,head,'--',*paths],cwd=ROOT,check=True)
    (run/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases=read(run/'cases.json')['loads']
    env=dict(os.environ,CAP288_EFFECTIVE_RUN=str(run),CAP288_EFFECTIVE_BATCHES='1,4,8',
             PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261103',
             TRITON_CACHE_DIR=str(run/'triton'),TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'))
    processes=[]
    reference_runtime=reference_environment=None
    def full(stage,entry,mode):
        nonlocal reference_runtime,reference_environment
        print('START',stage,flush=True)
        log=run/(stage+'.log')
        with log.open('w') as output:
            process=subprocess.run([sys.executable,'-u',str(ROOT/'load14_multi_token_attention/worker.py'),
                                    '--out',str(run/stage),'--entry',entry,'--mode',mode],
                                   cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        processes.append(dict(stage=stage,exit_code=process.returncode))
        write(run/'processes.json',processes)
        print('FINISH',stage,process.returncode,flush=True)
        if process.returncode:
            print('\n'.join(log.read_text().splitlines()[-60:]),flush=True)
            raise ValueError('Worker failed: '+stage)
        raw=stage_check(run/stage,mode,entry,cases)
        runtime=read(run/stage/'runtime.json')
        if runtime['metadata']['cap288_effective_batches']!=[1,4,8]:
            raise ValueError('Unexpected effective-length attention dispatch')
        environment=read(run/stage/'environment-after.json')
        if reference_runtime is None:
            reference_runtime,reference_environment=runtime,environment
        for key in ('assets','tokenizer_sha256','model_source_sha256','native_sha256'):
            if runtime[key]!=reference_runtime[key]:
                raise ValueError('Runtime identity changed: '+key)
        for key in ('torch','hip','arch','precision','tunable','loaded_libraries'):
            if environment[key]!=reference_environment[key]:
                raise ValueError('Environment changed: '+key)
        return raw
    full('tokens-A','control','tokens')
    full('tokens-B','candidate','tokens')
    raws={}
    for stages,label in ((POLICY['screen'],'screen'),(POLICY['confirmation'],'confirmation')):
        for stage in stages:
            raws[stage]=full(stage,'control' if stage.startswith('A') else 'candidate','bench')
        report=summarize(raws,stages)
        report.update(stage=label,decision=(('PERFORMANCE_CANDIDATE' if label=='confirmation' else 'POSITIVE_SCREEN')
                                           if report['positive'] else 'NO_GAIN'),
                      full_tokens='EXACT_4608',lifecycle='PASS',formal_abba='NOT_RUN',official_score='NOT_MEASURED')
        write(run/(label+'.json'),report)
        write(run/'report.json',report)
        print('DECISION',report['decision'],flush=True)
        if not report['positive']:
            return


def main():
    run=create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
    archive=run.with_suffix('.tar')
    code=1
    try:
        experiment(run)
        code=0
    except BaseException:
        failure=traceback.format_exc()
        (run/'failure.txt').write_text(failure)
        write(run/'report.json',dict(decision='INCONCLUSIVE',error=failure))
        traceback.print_exc()
    finally:
        write(run/'compiled-artifacts.json',{str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in run.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in ('.so','.hsaco')})
        (run/'exit-code.txt').write_text(str(code)+'\n')
        set_run_permissions(run)
        with tarfile.open(archive,'w',dereference=False) as tar:
            tar.add(run,arcname=run.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY',run,flush=True)
        print('EVIDENCE_TAR',archive,flush=True)
    return code


if __name__=='__main__':
    sys.exit(main())
