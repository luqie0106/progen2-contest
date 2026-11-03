"""One diagnostic of direct single-step vs router on the SAME model and Graph."""
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from mlp_native_common import write
from load14_multi_token_attention import run as launcher

FAILED_RUN=Path('/public/home/xdzs2026_b0651/results/20261103T115754Z-exp-load14-multi-token-attention-cxtd37yj')
POLICY=dict(scope='Load3 same-instance dispatch diagnostic',cycles=5,order=['A','B','B','A'],warmup_per_arm=3,
            A='Attention.generate direct call',B='combination generate dispatcher',
            retry=False,promotion=False,original_screen_decision='NO_GAIN')


def read(path):
    return json.loads(path.read_text())


def summary(rows):
    a=[r['time_s'] for r in rows if r['arm']=='A']
    b=[r['time_s'] for r in rows if r['arm']=='B']
    if len(a)!=10 or len(b)!=10:
        raise ValueError('Expected ten complete-generation samples per arm')
    return dict(direct_mean_s=statistics.mean(a),router_mean_s=statistics.mean(b),
                router_overhead_pct=100*(statistics.mean(b)/statistics.mean(a)-1),
                direct_cpu_mean_s=statistics.mean(r['cpu_s'] for r in rows if r['arm']=='A'),
                router_cpu_mean_s=statistics.mean(r['cpu_s'] for r in rows if r['arm']=='B'),
                cycle_deltas_s=[statistics.mean(r['time_s'] for r in rows if r['cycle']==i and r['arm']=='B')
                                -statistics.mean(r['time_s'] for r in rows if r['cycle']==i and r['arm']=='A')
                                for i in range(5)])


def worker(run):
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    import public_test as contest
    contest.configure_runtime()
    import torch
    from load14_multi_token_attention.solution import Solution,Attention
    from mlp_native_environment import environment,require_runtime
    from mlp_native_common import sha
    from full_step_graph_common import check_progress
    from mlp_native.runtime import load_native
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    env=environment(torch)
    require_runtime(torch,env)
    if not str(env['arch']).startswith('gfx936'):
        raise RuntimeError('Diagnostic requires real gfx936')
    write(run/'environment-before.json',env)
    model=Solution(ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
    case=next(c for c in read(run/'cases.json')['loads']
              if (c['batch_size'],c['prefix_tokens'],c['new_tokens'])==(4,32,512))
    native=load_native()
    runtime=dict(native_path=native.__file__,native_sha256=sha(native.__file__),
          model_source_sha256=sha(inspect.getsourcefile(type(model.model.transformer))),
          metadata=model.metadata,instance_id=id(model),
          direct_method=Attention.generate.__module__+'.'+Attention.generate.__qualname__,
          routed_method=Solution.generate.__module__+'.'+Solution.generate.__qualname__,
          assets={str(p.relative_to(model.model_dir)):sha(p) for p in sorted(model.model_dir.glob('*'))
                  if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
          tokenizer_sha256=sha(model.tokenizer_path))
    expected=read(FAILED_RUN/'tokens-A/runtime.json')
    for key in ('assets','tokenizer_sha256','model_source_sha256'):
        if runtime[key]!=expected[key]:
            raise ValueError('Model identity differs from the original screen: '+key)
    write(run/'runtime.json',runtime)
    import torch._inductor.compile_fx as compile_fx
    import triton.compiler.compiler as triton_compiler
    counts=dict(inductor=0,triton=0)
    for module,name,label in ((compile_fx,'compile_fx','inductor'),(triton_compiler,'compile','triton')):
        original=getattr(module,name)
        def wrap(fn,kind):
            def call(*a,**kw):
                counts[kind]+=1
                return fn(*a,**kw)
            return call
        setattr(module,name,wrap(original,label))
    functions=dict(A=lambda prefixes:Attention.generate(model,prefixes,512),
                   B=lambda prefixes:model.generate(prefixes,512))
    warmups=[]
    for _ in range(3):
        a=None
        for arm in ('A','B'):
            model.reset()
            outputs=functions[arm](case['warmup_prefixes'])
            torch.cuda.synchronize(model.device)
            contest.validate_outputs(outputs,4,512)
            if arm=='A':
                a=outputs
            elif outputs!=a:
                raise ValueError('Warmup route equality failed')
            warmups.append(dict(arm=arm,outputs=outputs))
    write(run/'warmups.json',warmups)
    compilation=dict(counts)
    anchor=Attention.diagnostics(model)
    rows=[]
    for cycle in range(5):
        for arm in POLICY['order']:
            model.reset()
            torch.cuda.synchronize(model.device)
            cpu_started=time.process_time()
            started=time.perf_counter()
            outputs=functions[arm](case['prefixes'])
            torch.cuda.synchronize(model.device)
            elapsed=time.perf_counter()-started
            cpu_elapsed=time.process_time()-cpu_started
            outputs=contest.validate_outputs(outputs,4,512)
            diagnostic=Attention.diagnostics(model)
            check_progress(diagnostic,'C',4,32,512)
            if any(diagnostic[k]!=anchor[k] for k in ('capture_count','kv_pointers')) or counts!=compilation:
                raise ValueError('Measured Graph/KV/compilation identity changed')
            if outputs!=case['reference_outputs']:
                raise ValueError('NUMERICAL_FAILURE: complete Load3 Token mismatch')
            row=dict(cycle=cycle,arm=arm,time_s=elapsed,cpu_s=cpu_elapsed,outputs=outputs,
                     exact=True,diagnostics=diagnostic,compilation=dict(counts))
            rows.append(row)
            write(run/'samples.json',rows)
            print('LOAD3_DIAGNOSTIC',cycle,arm,elapsed,'CPU_S',cpu_elapsed,flush=True)
    result=summary(rows)
    result.update(decision='DIAGNOSTIC_ONLY',policy=POLICY,original_screen_decision='NO_GAIN',
                  measured_tokens_exact=20*4*512,official_score='NOT_MEASURED')
    write(run/'report.json',result)
    write(run/'environment-after.json',environment(torch))
    print(json.dumps(result,indent=2),flush=True)


def experiment(run):
    if launcher.git('branch','--show-current')!='exp/load14-multi-token-attention' or launcher.git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Expected clean combination branch')
    failed=read(FAILED_RUN/'report.json')
    prior=read(FAILED_RUN/'identity.json')
    if failed['decision']!='NO_GAIN' or prior['head']!='ad996c539368cea8417af6abba6c39fd24b71572':
        raise ValueError('Unexpected original failed screen')
    for name,digest in prior['sources'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Calculation or original worker changed: '+name)
    identity=dict(head=launcher.git('rev-parse','HEAD'),branch=launcher.git('branch','--show-current'),
                  original_run=str(FAILED_RUN),original_execution=prior['head'],
                  sources=prior['sources'],diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(run/'identity.json',identity)
    write(run/'policy.json',POLICY)
    write(run/'original-report.json',failed)
    cases=(FAILED_RUN/'cases.json').read_bytes()
    if cases!=(ROOT/'public_test_data/public_cases.json').read_bytes():
        raise ValueError('Public case data changed since the original screen')
    (run/'cases.json').write_bytes(cases)
    env=dict(os.environ,CAP288_EFFECTIVE_RUN=str(run),CAP288_EFFECTIVE_BATCHES='1,4,8',
             PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',PROGEN_QK_JOINT_ROPE='1',
             PROGEN_QKV_GROUPED='1',PYTHONHASHSEED='20261103',TRITON_CACHE_DIR=str(run/'triton'),
             TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'))
    log=run/'load3.log'
    with log.open('w') as output:
        process=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(run)],
                               cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
    write(run/'processes.json',[dict(stage='load3-same-instance',exit_code=process.returncode)])
    print('\n'.join(log.read_text().splitlines()[-45:]),flush=True)
    if process.returncode:
        raise ValueError('Load3 diagnostic failed, inspect '+str(log))


def check(run):
    if (run/'exit-code.txt').read_text().strip()!='0' or read(run/'policy.json')!=POLICY:
        raise ValueError('Failed or unexpected diagnostic')
    if read(run/'original-report.json')['decision']!='NO_GAIN':
        raise ValueError('Original failed screen record changed')
    for name,digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    rows=read(run/'samples.json')
    if [(r['cycle'],r['arm']) for r in rows]!=[(i,a) for i in range(5) for a in POLICY['order']]:
        raise ValueError('Unexpected paired sample order')
    case=next(c for c in read(run/'cases.json')['loads']
              if (c['batch_size'],c['prefix_tokens'],c['new_tokens'])==(4,32,512))
    from full_step_graph_common import check_progress
    anchor=rows[0]['diagnostics']
    for row in rows:
        if row['outputs']!=case['reference_outputs'] or not row['exact']:
            raise ValueError('Raw Load3 Token mismatch')
        if any(not math.isfinite(row[k]) or row[k]<=0 for k in ('time_s','cpu_s')):
            raise ValueError('Invalid wall/CPU timing')
        check_progress(row['diagnostics'],'C',4,32,512)
        if any(row['diagnostics'][k]!=anchor[k] for k in ('capture_count','kv_pointers')):
            raise ValueError('Graph/KV identity changed')
        if row['compilation']!=rows[0]['compilation']:
            raise ValueError('Compiler counters changed')
    result=summary(rows)
    report=read(run/'report.json')
    for key,value in result.items():
        if isinstance(value,float):
            if not math.isclose(report[key],value,rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('Diagnostic summary mismatch: '+key)
        elif report[key]!=value:
            raise ValueError('Diagnostic summary mismatch: '+key)
    if report['decision']!='DIAGNOSTIC_ONLY' or report['original_screen_decision']!='NO_GAIN':
        raise ValueError('Unexpected diagnostic conclusion')
    print('OFFLINE_DIAGNOSTIC_CHECK_PASS; original four-load decision remains NO_GAIN')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        worker(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=='--check':
        check(Path(sys.argv[2]))
    elif len(sys.argv)==1:
        launcher.experiment=experiment
        sys.exit(launcher.main())
    else:
        raise SystemExit('Usage: diagnose_load3.py [--check RESULT_DIRECTORY]')
