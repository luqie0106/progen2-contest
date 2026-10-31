"""Independent performance screen: saved real GEMM pair and B8/8-token ABBA.
No profiler, search, precision-policy changes or expansion to full workloads.
"""
import argparse
import contextlib
import csv
from datetime import datetime,timezone
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics as S
import subprocess
import sys
import tempfile
import time
import traceback

from fc_out_model_check import ROOT,LOAD,TARGET,compare_capture,review as prior_review,write_json,contest
from fc_out_tunable_check import table_schema
from fc_out_perf_native import NativePair
from run_storage import set_run_permissions

VARIANTS={'A':'original/default','B':'all fc_out M8 fixed 8880','C':'same wrapper, scoped Default'}
SYSTEM_FFI_PRELOAD='/usr/lib/x86_64-linux-gnu/libffi.so.8'


def preload_context(environ):
    """Preserve the reported system FFI runtime; do not admit arbitrary tools."""
    raw=environ.get('LD_PRELOAD','')
    if not raw:return dict(raw=raw,libraries=[])
    if re.split(r'[:\s]+',raw.strip())!=[SYSTEM_FFI_PRELOAD]:
        raise ValueError('Unreviewed LD_PRELOAD: '+repr(raw)+'; only the reported system libffi runtime is allowed')
    path=Path(SYSTEM_FFI_PRELOAD).resolve(strict=True)
    loaded={line.split(maxsplit=5)[-1] for line in Path('/proc/self/maps').read_text().splitlines() if len(line.split(maxsplit=5))==6}
    if str(path) not in loaded:raise ValueError('Reported libffi preload not found in loaded process mappings')
    return dict(raw=raw,libraries=[dict(requested=SYSTEM_FFI_PRELOAD,resolved=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())])


def distribution(values):
    if not values or any(not math.isfinite(x) for x in values):raise ValueError('Missing/nonfinite samples')
    ordered=sorted(values);position=.95*(len(values)-1);lo=int(position)
    p95=ordered[lo]+(ordered[min(lo+1,len(values)-1)]-ordered[lo])*(position-lo)
    mean=S.mean(values)
    return dict(n=len(values),mean=mean,median=S.median(values),min=min(values),max=max(values),p95=p95,
                stdev=S.stdev(values) if len(values)>1 else 0,
                cv=(S.stdev(values)/abs(mean) if len(values)>1 and mean else None))


def paired(rows,comparison,metric,other='B'):
    rows=[x for x in rows if x['comparison']==comparison]
    blocks=sorted({x['block'] for x in rows});deltas=[];percent=[];a_all=[];b_all=[]
    for block in blocks:
        group=[x for x in rows if x['block']==block]
        if [x['variant'] for x in group]!=['A',other,other,'A']:raise ValueError('Incomplete/non-ABBA block')
        a=S.mean([group[i][metric] for i in (0,3)]);b=S.mean([group[i][metric] for i in (1,2)])
        if a<=0 or b<=0:raise ValueError('Nonpositive performance sample')
        deltas.append(a-b);percent.append((a-b)/a*100)
        a_all.extend(group[i][metric] for i in (0,3));b_all.extend(group[i][metric] for i in (1,2))
    if len(blocks)<8:raise ValueError('At least eight complete ABBA blocks required')
    rng=random.Random(20261031)
    boot=sorted(S.mean(rng.choices(deltas,k=len(deltas))) for _ in range(5000))
    ci=[boot[124],boot[4874]]
    half=len(deltas)//2;wins=sum(x>0 for x in deltas)
    stable=(ci[0]>0 and wins/len(deltas)>=.75 and S.mean(deltas[:half])>0 and S.mean(deltas[half:])>0)
    return dict(A=distribution(a_all),other=distribution(b_all),paired_saving=distribution(deltas),
                paired_reduction_percent=distribution(percent),bootstrap_mean_saving_ci95=ci,
                positive_blocks=wins,blocks=len(blocks),first_half_mean_saving=S.mean(deltas[:half]),
                second_half_mean_saving=S.mean(deltas[half:]),stable_positive=stable)


def scoped_forward(tunable,original,enabled):
    def forward(x):
        shape=tuple(x.shape)
        if shape==(8,32,6144):return original(x)
        if shape!=(8,1,6144) or not x.is_contiguous():raise ValueError('Unproven M8 input layout')
        tunable.enable(enabled)
        try:return original(x)
        finally:tunable.enable(False)
    return forward


class Router:
    """No hooks, counters, tensor copies or timing inside the measured forwards."""
    def __init__(self,torch,tunable,model,expected_paths):
        self.t,self.model=tunable,model;self.variant='A'
        self.modules={path+'.fc_out':m.fc_out for path,m in model.named_modules() if type(m).__name__=='ProGenMLP'}
        if list(self.modules)!=expected_paths:raise ValueError('Actual model fc_out paths differ from P0')
        for module in self.modules.values():
            if (not isinstance(module,torch.nn.Linear) or tuple(module.weight.shape)!=(1536,6144)
                    or module.bias is None or module.weight.dtype!=torch.float32 or 'forward' in module.__dict__):
                raise ValueError('Actual fc_out differs from P0')
        self.originals={p:m.forward for p,m in self.modules.items()}
        self.wrappers={v:{p:scoped_forward(tunable,original,v=='B') for p,original in self.originals.items()} for v in ('B','C')}

    def use(self,variant):
        if self.t.is_enabled() or self.t.tuning_is_enabled():raise ValueError('Route/search leaked between samples')
        if variant not in VARIANTS:raise ValueError('Unknown variant')
        for path,module in self.modules.items():
            if variant=='A':
                if 'forward' in module.__dict__:del module.forward
            else:module.forward=self.wrappers[variant][path]
        self.variant=variant

    def close(self):
        for module in self.modules.values():
            if 'forward' in module.__dict__:del module.forward


def inputs_and_context(config,role,report):
    # Record this before Torch/device initialization, including on rejection.
    report['ld_preload_raw']=os.environ.get('LD_PRELOAD','')
    report['ld_preload']=preload_context(os.environ)
    proof_dir=Path(config['proof']);proof=json.loads((proof_dir/'check/result.json').read_text())
    if (proof.get('all_fc_out') is not True or proof['load']!=LOAD or proof['diagnostic_tokens']!=8
            or not proof['token_comparisons']['candidate_free']['full_window_equal']):raise ValueError('Require passed all-layer 8-token P0 proof')
    if hashlib.sha256((proof_dir/'check/real_target.pt').read_bytes()).hexdigest()!=proof['real_target_sha256']:
        raise ValueError('Saved real activation/weight proof hash differs')
    contest.configure_runtime()
    import torch
    import torch.cuda.tunable as t
    if (torch.__version__,torch.version.git_version,torch.version.hip)!=(proof['torch'],proof['torch_git'],proof['hip']):raise ValueError('Software differs from P0')
    if str(torch.cuda.get_device_properties(0))!=proof['device']:raise ValueError('Device differs from P0')
    if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Initial Tunable/search must be disabled')
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':raise ValueError('Precision policy differs')
    if not str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'):raise ValueError('BLAS preference differs')
    output=Path(config['run'])/role
    required={'PYTORCH_TUNABLEOP_TUNING':'0','PYTORCH_TUNABLEOP_ROCBLAS_ENABLED':'1','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED':'0',
              'PYTORCH_TUNABLEOP_FILENAME':str(output/'bootstrap.csv'),'ROCBLAS_LAYER':'0' if role=='measure' else '3'}
    if any(os.environ.get(k)!=v for k,v in required.items()):raise ValueError('Private process settings differ')
    for key in ('PYTORCH_TUNABLEOP_ENABLED','ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT',
                'DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT','HSA_TOOLS_LIB','ROCP_TOOL_LIB','ROCPROFILER_LIBRARY'):
        if os.environ.get(key):raise ValueError('Inherited route/tool override: '+key+'='+repr(os.environ[key]))
    if role=='measure' and any(k.startswith('ROCBLAS_LOG_') and v for k,v in os.environ.items()):raise ValueError('Refuse BLAS logging in timing process')
    start=time.perf_counter();real=torch.load(proof_dir/'check/real_target.pt',map_location='cpu',weights_only=True)
    if ({k:tuple(v.shape) for k,v in real.items()}!=dict(input=(8,1,6144),weight=(1536,6144),bias=(1536,),output=(8,1,1536))
            or any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in real.values())):raise ValueError('Real FP32 tensor layout/values differ')
    report['saved_tensor_load_and_check_s']=time.perf_counter()-start
    torch.cuda.synchronize();start=time.perf_counter()
    x,weight,bias=[real[k].to('cuda:0') for k in ('input','weight','bias')];torch.cuda.synchronize()
    report['one_off_capture_H2D_s']=time.perf_counter()-start
    t.write_file_on_exit(False);t.set_filename(str(output/'bootstrap.csv'),insert_device_ordinal=False)
    def record_runtime():
        report.update(torch=torch.__version__,torch_git=torch.version.git_version,hip=torch.version.hip,device=proof['device'],
                      proof_sha256=hashlib.sha256((proof_dir/'check/result.json').read_bytes()).hexdigest(),
                      loaded_libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if any(name in line for name in ('librocblas','libhipblas','libtorch_hip'))}))
        if report['loaded_libraries']!=proof['loaded_libraries']:raise ValueError('Loaded libraries differ from P0')
    if role=='native_audit':
        # No Torch GEMM/BLAS handle in this process: its private native logger
        # must never share a file with the model's logger.
        record_runtime()
        return torch,t,proof,real,x,weight,bias
    # One real-input Default call initializes this process's candidate registry.
    # This is setup, not a repeated synthetic diagnostic or a timed sample.
    t.enable(True)
    try:
        with torch.inference_mode():y=torch.nn.functional.linear(x,weight,bias)
        torch.cuda.synchronize()
    finally:t.enable(False)
    report['setup_event']=dict(phase='real_default_setup',a=hex(weight.data_ptr()),b=hex(x.data_ptr()),c=hex(y.data_ptr()),selected=False)
    report['setup_comparison']=compare_capture(torch,real['output'],y.detach().cpu())
    if not report['setup_comparison']['finite']:raise ValueError('Nonfinite real setup output')
    del y
    if dict(t.get_validators())!=proof['validators'] or list(t.get_results()):raise ValueError('Live validators/results differ from P0')
    headers={name:(Path(torch.__file__).parent/'include/ATen/cuda/tunable'/name).read_text() for name in ('TunableGemm.h','GemmCommon.h','GemmRocblas.h')}
    entry=table_schema(headers,dict(transA='T',transB='N',m=1536,n=8,k=6144),8880)
    if list(entry)!=proof['table_entry']:raise ValueError('Live table schema differs')
    table=output/'fixed.csv'
    with table.open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerows(['Validator',k,v] for k,v in sorted(proof['validators'].items()));writer.writerow(entry)
    if not t.read_file(str(table)) or [list(v[:3]) for v in t.get_results()]!=[list(entry)]:raise ValueError('Private fixed table not adopted')
    record_runtime()
    return torch,t,proof,real,x,weight,bias


def load_model(torch,t,proof,real,report):
    start=time.perf_counter();print('BEGIN model_load',flush=True)
    solution=contest.load_solution(ROOT/'baseline',ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
    torch.cuda.synchronize();report['one_off_model_load_s']=time.perf_counter()-start
    if {p.dtype for p in solution.model.parameters()}!={torch.float32}:raise ValueError('Model is not FP32')
    for path,key in [(Path(inspect.getfile(type(solution.model))),'model_source_sha256'),(ROOT/'baseline/solution.py','baseline_source_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=proof[key]:raise ValueError('Runtime source differs from P0')
    router=Router(torch,t,solution.model,proof['fc_out_paths'])
    report['fc_out_paths']=list(router.modules)
    module=router.modules[TARGET]
    if not torch.equal(module.weight.detach().cpu(),real['weight']) or not torch.equal(module.bias.detach().cpu(),real['bias']):raise ValueError('Checkpoint layer-0 weights differ from saved capture')
    load=next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['id']==LOAD)
    contest.validate_prefixes(solution.tokenizer,load['prefixes'],8,32)
    print('END model_load',flush=True)
    return solution,router,load


def validate_tokens(outputs,load):
    outputs=contest.validate_outputs(outputs,8,8)
    expected=[s[:8] for s in load['reference_outputs']]
    if outputs!=expected:raise ValueError('Short-window tokens differ from public FP32 reference; performance screen invalid')
    return outputs


def audit(config,report):
    torch,t,proof,real,x,w,b=inputs_and_context(config,'audit',report)
    router=None;hooks=[];expected=[report['setup_event']];pending={}
    try:
        solution,router,load=load_model(torch,t,proof,real,report)
        def before(path):
            def hook(module,args):
                if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Audit saw route/search leak')
                if path in router.modules and tuple(args[0].shape)==(8,1,6144):
                    event=dict(phase=router.variant,module_path=path,a=hex(module.weight.data_ptr()),b=hex(args[0].data_ptr()),selected=router.variant=='B')
                    expected.append(event);pending[path]=event
            return hook
        def after(path):
            def hook(module,args,value):
                if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Audit saw unrestored route/search')
                if path in pending:pending.pop(path)['c']=hex(value.data_ptr())
            return hook
        for path,module in solution.model.named_modules():
            if isinstance(module,torch.nn.Linear):hooks.extend([module.register_forward_pre_hook(before(path)),module.register_forward_hook(after(path))])
        for variant in ('A','B','C'):
            print('AUDIT '+variant,flush=True);router.use(variant);solution.reset()
            report.setdefault('tokens',{})[variant]=validate_tokens(solution.generate(load['prefixes'],8),load)
        report['expected_native']=expected
    finally:
        for hook in hooks:hook.remove()
        if router is not None:router.close()
        t.enable(False)


def native_audit(config,report):
    torch,t,proof,real,x,w,b=inputs_and_context(config,'native_audit',report)
    pair=None;expected=[]
    try:
        pair=NativePair(torch,x,w,b,proof['library_version']);report['native_integer_abi']=pair.abi;report['native_library_version']=pair.version
        captures={}
        with torch.inference_mode():
            for variant in ('A','B'):
                pair.prepare();pair.launch(variant);torch.cuda.synchronize()
                captures[variant]=pair.output.detach().cpu().clone()
                expected.append(dict(phase='native_'+variant,a=hex(w.data_ptr()),b=hex(x.data_ptr()),c=hex(pair.output.data_ptr()),selected=variant=='B'))
        report['native_comparison']=compare_capture(torch,captures['A'],captures['B'])
        if not report['native_comparison']['finite']:raise ValueError('Nonfinite native pair output')
        torch.save(captures,Path(config['run'])/'native_audit/native_outputs.pt')
        report['expected_native']=expected
    finally:
        t.enable(False)
        if pair is not None:pair.close()


def review_trace(path,expected,fixed_count):
    native=[x for x in csv.reader(path.read_text().splitlines()) if x and x[0] in ('rocblas_sgemm','rocblas_gemm_ex')]
    decoded=[x for x in native if x[1:6]==['T','N','1536','8','6144']]
    if len(decoded)!=len(expected):raise ValueError(f'{path.parent.name} decode sequence count differs: expected {len(expected)}, captured {len(decoded)}')
    for row,event in zip(decoded,expected):
        if event['selected']:
            if (row[0]!='rocblas_gemm_ex' or len(row)!=25 or row[21:24]!=['1','8880','none']
                    or any(row[i]!='f32_r' for i in (8,11,15,18,20)) or [row[9],row[12],row[16],row[19]]!=['6144','6144','1536','1536'] or row[17]!=row[14]):raise ValueError('Audit fixed request differs')
            a,b,c,alpha,beta=row[7],row[10],row[14],row[6],row[13]
        else:
            if row[0]!='rocblas_sgemm' or len(row)!=15 or [row[8],row[10],row[13]]!=['6144','6144','1536']:raise ValueError('Audit Default request differs')
            a,b,c,alpha,beta=row[7],row[9],row[12],row[6],row[11]
        if (a,b,c)!=(event['a'],event['b'],event['c']) or float(alpha)!=1 or float(beta)!=1 or row[-1]!='atomics_allowed':raise ValueError('Audit pointer/scalar/mode differs')
    if sum(x[0]=='rocblas_gemm_ex' and (x[21]!='0' or x[22]!='0') for x in native)!=fixed_count:raise ValueError('Audit found unexpected fixed calls')
    return len(decoded)


def review_audit(run):
    audit=json.loads((run/'audit/result.json').read_text())
    direct=json.loads((run/'native_audit/result.json').read_text())
    if audit.get('status')!='completed' or direct.get('status')!='completed':raise ValueError('Audit process incomplete')
    layers=len(audit['fc_out_paths'])
    if len(audit['expected_native'])!=3*7*layers+1 or len(direct['expected_native'])!=2:raise ValueError('Audit expected model/native sequence count differs')
    model_count=review_trace(run/'audit/rocblas-trace.log',audit['expected_native'],7*layers)
    native_count=review_trace(run/'native_audit/rocblas-trace.log',direct['expected_native'],1)
    result=dict(passed=True,decode_requests=model_count+native_count,fixed_requests=7*layers+1,
                model_decode_requests=model_count,native_decode_requests=native_count,
                scope='current thin wrapper A/B/C and native pair, separate unmeasured processes/logs')
    write_json(run/'audit_review.json',result);return result


def measure(config,report):
    torch,t,proof,real,x,w,b=inputs_and_context(config,'measure',report)
    pair=None;router=None
    report.update(micro_samples=[],linear_samples=[],e2e_samples=[],toggle_samples=[],profiler_used=False,blas_logging=False)
    output=Path(config['run'])/'measure/result.json'
    try:
        pair=NativePair(torch,x,w,b,proof['library_version'])
        report['native_library_version']=pair.version
        events=[[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(config['micro_inner'])]
        for group in events:
            for event in group:event.record()
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(8):
                for variant in ('A','B'):pair.prepare();pair.launch(variant)
            torch.cuda.synchronize()
            for block in range(config['blocks']):
                print(f'MICRO ABBA {block+1}/{config["blocks"]}',flush=True)
                for variant in ('A','B','B','A'):
                    torch.cuda.synchronize();host=[];prep=[];start=time.perf_counter_ns()
                    for group in events:
                        group[0].record();tick=time.perf_counter_ns();pair.prepare();prep.append((time.perf_counter_ns()-tick)/1000)
                        group[1].record();group[2].record();tick=time.perf_counter_ns();pair.launch(variant);host.append((time.perf_counter_ns()-tick)/1000);group[3].record()
                    torch.cuda.synchronize();wall=(time.perf_counter_ns()-start)/1000/len(events)
                    row=dict(comparison='native',block=block,variant=variant,gemm_event_us=S.mean(g[2].elapsed_time(g[3])*1000 for g in events),
                             bias_event_us=S.mean(g[0].elapsed_time(g[1])*1000 for g in events),native_api_submit_us=S.mean(host),
                             bias_api_submit_us=S.mean(prep),instrumented_wall_us=wall,
                             gemm_events_us=[g[2].elapsed_time(g[3])*1000 for g in events],native_api_submissions_us=host)
                    report['micro_samples'].append(row)
                write_json(output,report)
        pair.close();pair=None
        original=lambda value:torch.nn.functional.linear(value,w,b)
        linear={'A':original,'B':scoped_forward(t,original,True),'C':scoped_forward(t,original,False)}
        with torch.inference_mode():
            for _ in range(8):
                for variant in ('A','B','C'):linear[variant](x)
            torch.cuda.synchronize()
            for block in range(config['blocks']):
                for comparison,other in [('linear_route','B'),('linear_wrap','C')]:
                    for variant in ('A',other,other,'A'):
                        torch.cuda.synchronize();host=[]
                        for group in events:
                            group[0].record();start=time.perf_counter_ns();value=linear[variant](x);host.append((time.perf_counter_ns()-start)/1000);group[3].record();del value
                        torch.cuda.synchronize()
                        report['linear_samples'].append(dict(comparison=comparison,block=block,variant=variant,host_submit_us=S.mean(host),
                            linear_event_us=S.mean(g[0].elapsed_time(g[3])*1000 for g in events),host_submissions_us=host))
                write_json(output,report)
        # Do not keep microbenchmark events in the model timing path.
        del events,linear,original,x,w,b
        solution,router,load=load_model(torch,t,proof,real,report)
        for _ in range(config['warmup']):
            for variant in ('A','B','C'):
                router.use(variant);solution.reset();validate_tokens(solution.generate(load['prefixes'],8),load);torch.cuda.synchronize()
        for block in range(config['blocks']):
            print(f'MODEL ABBA/control {block+1}/{config["blocks"]}',flush=True)
            for comparison,other in [('end_to_end','B'),('route_control','C')]:
                for variant in ('A',other,other,'A'):
                    router.use(variant);solution.reset();torch.cuda.synchronize()
                    start=time.perf_counter_ns();tokens=solution.generate(load['prefixes'],8);torch.cuda.synchronize();elapsed=(time.perf_counter_ns()-start)/1e6
                    tokens=validate_tokens(tokens,load)
                    if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Timed call did not restore route/search')
                    report['e2e_samples'].append(dict(comparison=comparison,block=block,variant=variant,wall_ms=elapsed,outputs=tokens))
            write_json(output,report)
        router.use('A');torch.cuda.synchronize()
        for block in range(5):
            for variant,enabled in [('B',True),('C',False)]:
                for _ in range(100):t.enable(enabled);t.enable(False)
                start=time.perf_counter_ns()
                for _ in range(10000):t.enable(enabled);t.enable(False)
                report['toggle_samples'].append(dict(block=block,variant=variant,two_setters_ns=(time.perf_counter_ns()-start)/10000))
        report['timing_complete']=True
    finally:
        if router is not None:router.close()
        t.enable(False)
        if pair is not None:pair.close()


def summarize(run):
    config=json.loads((run/'config.json').read_text());audit=review_audit(run);r=json.loads((run/'measure/result.json').read_text())
    if not audit['passed'] or r.get('status')!='completed' or not r.get('timing_complete'):raise ValueError('Incomplete audit/timing; no benefit conclusion')
    if (len(r['micro_samples'])!=config['blocks']*4 or len(r['linear_samples'])!=config['blocks']*8
            or len(r['e2e_samples'])!=config['blocks']*8):raise ValueError('Incomplete samples')
    original=json.loads((run/'audit/result.json').read_text())
    direct=json.loads((run/'native_audit/result.json').read_text())
    for key in ('proof_sha256','torch','torch_git','hip','device','loaded_libraries','ld_preload'):
        if original[key]!=r[key]:raise ValueError('Audit/timing environment differs: '+key)
        if direct[key]!=r[key]:raise ValueError('Native audit/timing environment differs: '+key)
    if original['fc_out_paths']!=r['fc_out_paths'] or direct['native_library_version']!=r['native_library_version']:
        raise ValueError('Audit/timing model or native version differs')
    if r['profiler_used'] is not False or r['blas_logging'] is not False:raise ValueError('Timing must be unprofiled and without BLAS logging')
    load=next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['id']==LOAD)
    for row in r['e2e_samples']:
        validate_tokens(row['outputs'],load)
    micro={key:paired(r['micro_samples'],'native',key) for key in ('gemm_event_us','bias_event_us','native_api_submit_us','bias_api_submit_us','instrumented_wall_us')}
    linear={group:{key:paired(r['linear_samples'],group,key,other) for key in ('host_submit_us','linear_event_us')}
            for group,other in [('linear_route','B'),('linear_wrap','C')]}
    e2e=paired(r['e2e_samples'],'end_to_end','wall_ms');control=paired(r['e2e_samples'],'route_control','wall_ms','C')
    result=dict(status='completed',scope=f'real layer-0 saved GEMM; baseline all-{len(r["fc_out_paths"])}-layer B8/8-token model',
                end_to_end=e2e,route_control=control,native_micro=micro,saved_input_linear=linear,
                linear_candidate_extra_submit_us=-linear['linear_route']['host_submit_us']['paired_saving']['mean'],
                linear_wrapper_extra_submit_us=-linear['linear_wrap']['host_submit_us']['paired_saving']['mean'],
                toggle_two_setters_ns={v:distribution([x['two_setters_ns'] for x in r['toggle_samples'] if x['variant']==v]) for v in ('B','C')},
                setup={k:v for k,v in r.items() if k.endswith('_s')},
                route_extra_wall_ms=-control['paired_saving']['mean'],
                route_extra_wall_ci95_ms=[-x for x in reversed(control['bootstrap_mean_saving_ci95'])],
                decision='plan_full_numerical_acceptance' if e2e['stable_positive'] else 'stop_this_direction',
                next_action=('Plan full 256-token and four-load numerical acceptance; do not run automatically.' if e2e['stable_positive']
                             else 'No stable positive end-to-end gain: stop this direction; do not expand precision validation.'),
                numerical_acceptance='not_assessed',full_workload_tested=False,
                notes=['GEMM event time is a stream-bracket elapsed interval, may include host launch gaps; not summed kernel duration.',
                       'Micro wall includes event instrumentation; never substitute it for inference wall.',
                       'CPU API submission, bias event time and GEMM event time overlap; do not add/subtract them as a decomposition.',
                       'C uses the same wrapper with disabled Default scope; C-A estimates whole-wrapper cost including its API/device interaction, not pure CPU time.',
                       'Saved-input Linear host submission includes Python/ATen routing, allocation/bias preparation and native API submission; B-A is their combined difference, not isolated Tunable lookup cost.',
                       'Bootstrap CI resamples whole ABBA blocks, assumes block independence; stability is within this run, not an official speed claim.',
                       'Stable positive requires CI lower>0, >=75% winning blocks and positive first/second half means; micro gains alone never pass.',
                       'Clocks/temperature are not fixed by this script; raw block trends/variance are retained.'])
    write_json(run/'summary.json',result)
    lines=['# fc_out performance screen','',f'Decision: **{result["decision"]}**',result['next_action'],'',
           '|Measure|A mean|B/C mean|Mean paired reduction|95% CI of mean saving|Winning blocks|',
           '|---|---:|---:|---:|---|---:|']
    for name,z,unit in [('End-to-end A/B',e2e,'ms'),('Wrapper control A/C',control,'ms'),('Native GEMM event',micro['gemm_event_us'],'us'),('Native API submit',micro['native_api_submit_us'],'us'),('Bias reset event',micro['bias_event_us'],'us'),('Linear host submit A/B',linear['linear_route']['host_submit_us'],'us'),('Linear wrapper submit A/C',linear['linear_wrap']['host_submit_us'],'us')]:
        lines.append(f'|{name} ({unit})|{z["A"]["mean"]:.6g}|{z["other"]["mean"]:.6g}|{z["paired_reduction_percent"]["mean"]:.3f}%|{z["bootstrap_mean_saving_ci95"]}|{z["positive_blocks"]}/{z["blocks"]}|')
    lines+=['','Raw per-leg/per-block samples, p95/stdev/CV and first/second-half trends are in measure/result.json and summary.json.','',*['- '+x for x in result['notes']]]
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(decision=result['decision'],end_to_end_reduction_percent=e2e['paired_reduction_percent']['mean'],report=str(run/'REPORT.md')),indent=2))
    return result


def worker(config,role):
    report=dict(status='running',role=role,numerical_acceptance='not_assessed',full_workload_tested=False)
    path=Path(config['run'])/role/'result.json';rc=1
    try:
        {'audit':audit,'native_audit':native_audit,'measure':measure}[role](config,report);report['status']='completed';rc=0
    except BaseException as error:report.update(status='failed',error=str(error),traceback=traceback.format_exc())
    finally:write_json(path,report)
    return rc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--proof',type=Path)
    parser.add_argument('--blocks',type=int,default=12);parser.add_argument('--micro-inner',type=int,default=16);parser.add_argument('--warmup',type=int,default=3)
    mode=parser.add_mutually_exclusive_group();mode.add_argument('--worker',choices=['audit','native_audit','measure']);mode.add_argument('--summarize',action='store_true')
    args=parser.parse_args();run=args.run.resolve()
    if args.summarize:summarize(run);return 0
    if args.worker:return worker(json.loads((run/'config.json').read_text()),args.worker)
    if args.proof is None or args.blocks<8 or args.micro_inner<1 or args.warmup<1:parser.error('Require --proof, blocks>=8, micro-inner>=1, warmup>=1')
    run.mkdir(parents=True,exist_ok=True)
    if any(run.iterdir()):raise ValueError('Run directory must be empty; never select old results')
    proof=args.proof.resolve()
    # Reuse existing evidence offline; no synthetic or enlarged precision probe.
    with tempfile.TemporaryDirectory() as d:
        copy=Path(d);(copy/'check').mkdir()
        for name in ('check/result.json','rocblas-trace.log'):shutil.copyfile(proof/name,copy/name)
        with contextlib.redirect_stdout(io.StringIO()):
            if prior_review(copy)!=0:raise ValueError('Existing all-layer P0 native proof failed review')
    config=dict(run=str(run),proof=str(proof),blocks=args.blocks,micro_inner=args.micro_inner,warmup=args.warmup)
    write_json(run/'config.json',config)
    meta=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),config=config,
              git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              git_status=subprocess.check_output(['git','status','--short'],text=True),
              source_sha256={name:hashlib.sha256((ROOT/'tools'/name).read_bytes()).hexdigest() for name in ('fc_out_perf_screen.py','fc_out_perf_native.py')})
    write_json(run/'metadata.json',meta);print('Performance screen output: '+str(run),flush=True)
    try:
        for role in ('audit','native_audit','measure'):
            folder=run/role;folder.mkdir();env=dict(os.environ)
            for key in list(env):
                if key.startswith('ROCBLAS_LOG_'):del env[key]
            env.update(PYTORCH_TUNABLEOP_TUNING='0',PYTORCH_TUNABLEOP_ROCBLAS_ENABLED='1',PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED='0',
                       PYTORCH_TUNABLEOP_FILENAME=str(folder/'bootstrap.csv'),ROCBLAS_LAYER='0' if role=='measure' else '3')
            if role!='measure':env.update(ROCBLAS_LOG_TRACE_PATH=str(folder/'rocblas-trace.log'),ROCBLAS_LOG_BENCH_PATH=str(folder/'rocblas-bench.log'))
            print('BEGIN '+role,flush=True)
            with (folder/'stdout.log').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
                p=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--run',str(run),'--worker',role],env=env,stdout=stdout,stderr=stderr)
            meta[role+'_exit']=p.returncode;write_json(run/'metadata.json',meta)
            if p.returncode:raise RuntimeError(role+' worker failed; inspect this run logs/result.json')
            if role=='native_audit':review_audit(run)
            print('END '+role,flush=True)
        summarize(run);meta['status']='completed';return 0
    except BaseException as error:meta.update(status='failed',error=str(error));raise
    finally:write_json(run/'metadata.json',meta);set_run_permissions(run)


if __name__=='__main__':raise SystemExit(main())
