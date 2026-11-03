"""Validate the newly scoped Load2/3 projection on the Load1/4 multi-token route."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from mlp_native_common import write
from load14_multi_token_attention import run as common
from load23_scoped.config import JOINED_SHAPES

PREVIOUS = 'e3a9746fc6327ee0a44d3bedf76405db5d246b5d'
DONOR = 'bb6274bb5e5f4bb4d73affc6934e227a7f0e64fe'
POLICY = dict(previous_combination=PREVIOUS, load23_source=DONOR, base=common.BASE,
              joined_shapes=[[4,544],[8,288]], multi_token_requests=[[1,256],[4,64]],
              screen=['A0','B0'], confirmation=['A1','B1','B2','A2'], warmup=3, repeat=5,
              rule='Load2/3 mean reductions >1%; target mirrors positive; Load1/4 mean and mirror regressions <1%; four-load sum decreases',
              control='Load1/4 K16 plus effective-length attention',
              candidate='same request routes plus scoped F168 on Load2/3',
              profiler=False, automatic_retry=False, automatic_merge=False)


def summarize(raws, stages):
    return common.summarize(raws, stages, modified_loads=(1,2), minimum_reduction=1, check_all_mirrors=True)


def check_captures(folder, entry):
    records = common.read(folder/'capture-callables.json')
    shapes = {tuple(row['shape']) for row in records}
    if not {(1,288),(8,288),(4,544)}.issubset(shapes):
        raise ValueError('Missing public single-step capture shape')
    for row in records:
        shape = tuple(row['shape'])
        joined = entry=='candidate' and shape in JOINED_SHAPES
        expected_projection = ('load23_joined.solution.Solution._joined_projection' if joined
                               else 'joined_gemm_inductor.solution.Solution._joined_projection')
        expected_attention = ('long_kv_attention.solution.Solution._long_attention' if shape==(4,544)
                              else 'cap288_effective_length.solution.Solution.fused_attention')
        if shape not in ((1,288),(8,288),(4,544)):
            raise ValueError('Unexpected captured single-step shape')
        if row['projection']!=expected_projection or row['attention']!=expected_attention:
            raise ValueError('Actual projection/attention callable differs from the scoped route')
        if not row['fused_step'] or row['calls']!={'_joined_projection':108,'_attention_fn':108,
                                                  '_rope_cache':108,'_compiled_tail':104}:
            raise ValueError('Full-step captured call counts differ')


def experiment(run):
    git = common.git
    head = git('rev-parse','HEAD')
    if git('branch','--show-current')!='exp/load14-multi-token-load23-scoped' or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Expected clean scoped combination branch')
    if JOINED_SHAPES!=frozenset(((8,288),(4,544))):
        raise ValueError('Joined scope must include only Load2/3')
    for ancestor in (common.BASE,PREVIOUS,DONOR):
        subprocess.run(['git','merge-base','--is-ancestor',ancestor,head],cwd=ROOT,check=True)
    stable = ['baseline','submission','public_test.py','public_test_data/public_cases.json','tools/benchmark_inference.py',
              'tools/bench_joined_gemm_inductor.py','long_kv_attention','attention_cap288',
              'joined_inductor_dataflow_tail','joined_gemm_inductor','graph_dataflow_compiled_tail',
              'graph_dataflow_fusion','compiled_decode_tail','cross_module_gemm','full_step_graph',
              'mlp_native','mlp_block_dispatch','mlp_native_decode_only/core.py','progen2/models']
    previous_math = ['load14_multi_token_attention/solution.py','multi_token_verification','cap288_effective_length']
    donor_math = ['load23_scoped/solution.py','load23_attention/solution.py','load23_joined/solution.py',
                  'persistent_decode/kernel.py']
    for reference,paths in ((common.BASE,stable),(PREVIOUS,previous_math),(DONOR,donor_math)):
        subprocess.run(['git','diff','--quiet',reference,head,'--',*paths],cwd=ROOT,check=True)
    sources = git('ls-files','load14_load23_scoped','load14_multi_token_attention','load23_scoped',
                  'load23_attention','load23_joined','persistent_decode/kernel.py',
                  'multi_token_verification','cap288_effective_length','tools/multi_token_full.py',*stable).splitlines()
    write(run/'identity.json',dict(head=head,branch=git('branch','--show-current'),base=common.BASE,
          previous_combination=PREVIOUS,load23_source=DONOR,status=git('status','--porcelain'),
          cases_sha256=hashlib.sha256((ROOT/'public_test_data/public_cases.json').read_bytes()).hexdigest(),
          source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources
                         if (ROOT/p).is_file() and (ROOT/p).suffix in ('.py','.cpp')}))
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
        target = ROOT/('load14_load23_scoped' if entry=='candidate' else 'load14_multi_token_attention')
        print('START',stage,flush=True)
        log = run/(stage+'.log')
        with log.open('w') as output:
            process = subprocess.run([sys.executable,'-u',str(ROOT/'load14_multi_token_attention/worker.py'),
                                      '--out',str(run/stage),'--entry','candidate','--mode',mode,
                                      '--submission',str(target),'--capture-callables'],
                                     cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        processes.append(dict(stage=stage,entry=entry,exit_code=process.returncode))
        write(run/'processes.json',processes)
        print('FINISH',stage,process.returncode,flush=True)
        if process.returncode:
            print('\n'.join(log.read_text().splitlines()[-60:]),flush=True)
            raise ValueError('Worker failed: '+stage)
        raw = common.stage_check(run/stage,mode,'candidate',cases)
        check_captures(run/stage,entry)
        runtime = common.read(run/stage/'runtime.json')
        environment = common.read(run/stage/'environment-after.json')
        if runtime['entry']!=str(target) or runtime['metadata']['cap288_effective_batches']!=[1,4,8]:
            raise ValueError('Wrong actual entry or effective-length attention scope')
        if entry=='candidate' and runtime['metadata']['joined_shapes']!=[[4,544],[8,288]]:
            raise ValueError('Load4 or B1 incorrectly included in joined scope')
        if reference_runtime is None:
            reference_runtime,reference_environment = runtime,environment
        for key in ('assets','tokenizer_sha256','model_source_sha256','native_sha256','triton_version'):
            if runtime[key]!=reference_runtime[key]:
                raise ValueError('Runtime identity changed: '+key)
        for key in ('torch','hip','arch','precision','tunable','loaded_libraries'):
            if environment[key]!=reference_environment[key]:
                raise ValueError('Environment changed: '+key)
        return raw

    full('tokens-A','control','tokens')
    full('tokens-B','candidate','tokens')
    raws = {}
    for stages,label in ((POLICY['screen'],'screen'),(POLICY['confirmation'],'confirmation')):
        for stage in stages:
            raws[stage] = full(stage,'control' if stage.startswith('A') else 'candidate','bench')
        report = summarize(raws,stages)
        report.update(stage=label,decision=(('PERFORMANCE_CANDIDATE' if label=='confirmation' else 'POSITIVE_SCREEN')
                                           if report['positive'] else 'NO_GAIN'),
                      full_tokens='EXACT_4608',lifecycle='PASS',capture_routes='PASS',
                      formal_abba='NOT_RUN',official_score='NOT_MEASURED')
        write(run/(label+'.json'),report)
        write(run/'report.json',report)
        print('DECISION',report['decision'],flush=True)
        if not report['positive']:
            return


if __name__=='__main__':
    common.experiment = experiment
    sys.exit(common.main())
