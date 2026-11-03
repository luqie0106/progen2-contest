"""Latest integration versus preserved combination: full Tokens, then ABBA."""
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from mlp_native_common import write
from load14_multi_token_attention import run as common
from load14_load23_scoped.run import check_captures

BASE = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
SOURCE = '03e3735bc4cc3a57640e991f044fd26f8a26c0d6'
BRANCH = 'exp/load14-k16-load23-scoped-premerge'
STAGES = ['A1', 'B1', 'B2', 'A2']
POLICY = dict(base=BASE, source=SOURCE, stages=STAGES, warmup=3, repeat=5,
              control='submission (latest integration)', candidate='load14_load23_scoped',
              rule='Load2/3 mean reductions >1% and both mirrors positive; Load1/4 mean and mirror regressions <1%; four-load sum decreases',
              multi_token_requests=[[1,256],[4,64]], joined_shapes=[[4,544],[8,288]],
              profiler=False, automatic_retry=False, automatic_merge=False)


def summarize(raws):
    report = common.summarize(raws, STAGES, modified_loads=(1,2),
                              minimum_reduction=1, check_all_mirrors=True)
    for row in report['loads']:
        row['mirror_reduction_pct'] = {
            n: 100*(1-statistics.mean(row['samples_s']['B'+n]) /
                    statistics.mean(row['samples_s']['A'+n])) for n in ('1','2')}
    report.update(decision='MERGE_ACCEPT' if report['positive'] else 'NO_GAIN',
                  full_tokens='EXACT_4608_PER_ARM', lifecycle='PASS', capture_routes='PASS',
                  formal_abba='COMPLETED', official_score='NOT_MEASURED')
    return report


def check_control_captures(folder):
    rows = common.read(folder/'capture-callables.json')
    if {tuple(r['shape']) for r in rows} != {(1,288),(8,288),(4,544),(4,576)}:
        raise ValueError('Incomplete integration capture routes')
    for row in rows:
        attention = ('long_kv_attention.solution.Solution._long_attention' if row['shape'][1] in (544,576)
                     else 'attention_cap288.solution.fused_attention')
        if (row['attention'] != attention or not row['fused_step'] or
                row['projection'] != 'joined_gemm_inductor.solution.Solution._joined_projection' or
                row['calls'] != dict(_joined_projection=108, _attention_fn=108,
                                     _rope_cache=108, _compiled_tail=104)):
            raise ValueError('Wrong integration Kernel/Graph route')


def experiment(run):
    head = common.git('rev-parse','HEAD')
    if common.git('branch','--show-current') != BRANCH or common.git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Expected clean premerge branch')
    for ancestor in (BASE,SOURCE):
        subprocess.run(['git','merge-base','--is-ancestor',ancestor,head],cwd=ROOT,check=True)
    for reference, paths in ((BASE,['submission','baseline','public_test.py','tools/benchmark_inference.py',
                                   'long_kv_attention','attention_cap288','joined_gemm_inductor']),
                             (SOURCE,['load14_load23_scoped/solution.py','load14_multi_token_attention/solution.py',
                                      'multi_token_verification','cap288_effective_length','load23_scoped',
                                      'load23_attention','load23_joined','persistent_decode/kernel.py'])):
        subprocess.run(['git','diff','--quiet',reference,head,'--',*paths],cwd=ROOT,check=True)
    write(run/'identity.json',dict(head=head,base=BASE,source=SOURCE,branch=BRANCH,
                                  status=common.git('status','--porcelain')))
    write(run/'policy.json',POLICY)
    (run/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    cases = common.read(run/'cases.json')['loads']
    env = dict(os.environ,CAP288_EFFECTIVE_RUN=str(run),CAP288_EFFECTIVE_BATCHES='1,4,8',
               PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
               PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261103',
               TRITON_CACHE_DIR=str(run/'triton'),TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'))
    processes = []
    reference_runtime = reference_environment = None

    def full(stage, entry, mode):
        nonlocal reference_runtime, reference_environment
        target = ROOT/('submission' if entry=='control' else 'load14_load23_scoped')
        print('START',stage,flush=True)
        log = run/(stage+'.log')
        with log.open('w') as output:
            process = subprocess.run([sys.executable,'-u',str(ROOT/'load14_multi_token_attention/worker.py'),
                                      '--out',str(run/stage),'--entry',entry,'--mode',mode,
                                      '--submission',str(target),'--capture-callables'],
                                     cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        processes.append(dict(stage=stage,entry=entry,exit_code=process.returncode))
        write(run/'processes.json',processes)
        print('FINISH',stage,process.returncode,flush=True)
        if process.returncode:
            print('\n'.join(log.read_text().splitlines()[-60:]),flush=True)
            raise ValueError('Worker failed: '+stage)
        raw = common.stage_check(run/stage,mode,entry,cases)
        if entry=='control':
            check_control_captures(run/stage)
        else:
            check_captures(run/stage,'candidate')
        runtime = common.read(run/stage/'runtime.json')
        environment = common.read(run/stage/'environment-after.json')
        if runtime['entry'] != str(target):
            raise ValueError('Wrong actual entry')
        if entry=='candidate' and (runtime['metadata']['joined_shapes'] != [[4,544],[8,288]] or
                                   runtime['metadata']['multi_token_requests'] != [[1,256],[4,64]]):
            raise ValueError('Wrong candidate dispatch scope')
        if reference_runtime is None:
            reference_runtime, reference_environment = runtime, environment
        for key in ('assets','tokenizer_sha256','model_source_sha256','native_sha256','triton_version'):
            if runtime[key] != reference_runtime[key]:
                raise ValueError('Runtime identity changed: '+key)
        for key in ('torch','hip','arch','precision','tunable','loaded_libraries'):
            if environment[key] != reference_environment[key]:
                raise ValueError('Environment changed: '+key)
        return raw

    full('tokens-A','control','tokens')
    full('tokens-B','candidate','tokens')
    raws = {stage: full(stage,'control' if stage.startswith('A') else 'candidate','bench')
            for stage in STAGES}
    report = summarize(raws)
    write(run/'report.json',report)
    print('DECISION',report['decision'],flush=True)
    print('TOTAL_REDUCTION_PCT',report['total_reduction_pct'],flush=True)


def review(run):
    if (run/'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Run did not complete successfully')
    if common.read(run/'policy.json') != POLICY:
        raise ValueError('Frozen policy differs')
    cases = common.read(run/'cases.json')['loads']
    raws = {}
    for stage in ['tokens-A','tokens-B']+STAGES:
        entry = 'control' if stage in ('tokens-A','A1','A2') else 'candidate'
        raw = common.stage_check(run/stage,'tokens' if stage.startswith('tokens') else 'bench',entry,cases)
        if entry=='control':
            check_control_captures(run/stage)
        else:
            check_captures(run/stage,'candidate')
        if stage in STAGES:
            raws[stage] = raw
    report = summarize(raws)
    if report != common.read(run/'report.json'):
        raise ValueError('Saved report differs from complete raw samples')
    print(report)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--review':
        review(Path(sys.argv[2]).resolve())
    else:
        common.experiment = experiment
        sys.exit(common.main())
