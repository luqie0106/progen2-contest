"""Untimed B8/8-token fc_out diagnostic; one layer or opt-in all layers, no search."""
import argparse
import contextlib
import csv
import ctypes as C
import hashlib
import io
import inspect
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

from fc_out_tunable_check import review as review_isolation, scoped_linear_call, table_schema
from fc_out_solution_check import compare_values
from diagnose_precision import capture, build_reports, contest, ROOT
from run_storage import set_run_permissions

TARGET='transformer.h.0.mlp.fc_out'
LOAD='load2_b8_l32_g256'
PHASES=['reference','default_repeat','candidate_free','candidate_shared','restored_default']
REPLAYS=['replay_default','replay_default_repeat','replay_candidate','replay_candidate_repeat']


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def selected(phase,path,shape,targets=None):
    return path in (targets if targets is not None else [TARGET]) and tuple(shape)==(8,1,6144) and phase in (
        'candidate_free','candidate_shared','replay_candidate','replay_candidate_repeat')


class ModelScope:
    """Temporary serial wrapper; original module and parameters stay in place."""
    def __init__(self,torch,tunable,model,report,all_fc_out=False):
        self.torch,self.t,self.model,self.r=torch,tunable,model,report
        self.phase='';self.pending={};self.handles=[];self.real={};self.replay_input=None
        modules=dict(model.named_modules())
        self.fc_out={path+'.fc_out':module.fc_out for path,module in modules.items()
                     if type(module).__name__=='ProGenMLP'}
        if TARGET not in self.fc_out:raise ValueError('Actual model target path/type not found')
        for path,module in self.fc_out.items():
            if (not isinstance(module,torch.nn.Linear) or tuple(module.weight.shape)!=(1536,6144)
                    or module.bias is None or tuple(module.bias.shape)!=(1536,)):
                raise ValueError('Unexpected actual fc_out structure: '+path)
        self.target=self.fc_out[TARGET]
        self.targets=list(self.fc_out) if all_fc_out else [TARGET]
        if any('forward' in self.fc_out[path].__dict__ for path in self.targets):
            raise ValueError('Target already has an instance forward override')
        self.originals={path:self.fc_out[path].forward for path in self.targets}
        report['target_paths']=self.targets
        report['all_fc_out']=all_fc_out
        report['fc_out_paths']=list(self.fc_out)
        report['linear_paths']=[path for path,module in modules.items() if isinstance(module,torch.nn.Linear)]
        report['linear_entry_counts']={path:0 for path in report['linear_paths']}
        report['linear_exit_counts']={path:0 for path in report['linear_paths']}
        report['non_target_linear_checks']=0

    def install(self):
        for path,module in self.model.named_modules():
            if isinstance(module,self.torch.nn.Linear):
                self.handles.append(module.register_forward_pre_hook(self.before(path)))
                self.handles.append(module.register_forward_hook(self.after(path)))
        for path in self.targets:self.fc_out[path].forward=self.forward_for(path)

    def forward_for(self,path):
        def forward(x):return self.forward(path,x)
        return forward

    def before(self,path):
        def hook(module,args):
            if self.t.is_enabled() or self.t.tuning_is_enabled():raise ValueError('Linear entered with route/search enabled: '+path)
            self.r['linear_entry_counts'][path]+=1
            if path not in self.targets:self.r['non_target_linear_checks']+=1
            if path in self.fc_out:
                x=args[0];shape=list(x.shape)
                if shape not in ([8,32,6144],[8,1,6144]) or x.dtype!=self.torch.float32 or not x.is_contiguous():
                    raise ValueError('Unproven actual fc_out input layout: '+str(shape))
                entry=dict(phase=self.phase,module_path=path,input_shape=shape,input_stride=list(x.stride()),
                           a=hex(module.weight.data_ptr()),b=hex(x.data_ptr()),selected=selected(self.phase,path,shape,self.targets),
                           enabled_before=False,enabled_during=False,enabled_after=False)
                self.pending[path]=entry;self.r['fc_out_calls'].append(entry)
        return hook

    def after(self,path):
        def hook(module,args,output):
            if self.t.is_enabled() or self.t.tuning_is_enabled():raise ValueError('Linear left route/search enabled: '+path)
            self.r['linear_exit_counts'][path]+=1
            if path in self.fc_out:
                entry=self.pending.pop(path)
                if output.dtype!=self.torch.float32 or list(output.shape)!=entry['input_shape'][:-1]+[1536]:
                    raise ValueError('Actual fc_out output layout differs')
                entry['c']=hex(output.data_ptr())
        return hook

    def forward(self,path,x):
        entry=self.pending[path]
        bootstrap=path==TARGET and self.phase=='reference' and tuple(x.shape)==(8,1,6144) and not self.real
        entry['bootstrap_default']=bootstrap
        if entry['selected'] or bootstrap:
            output=scoped_linear_call(self.t,lambda:self.originals[path](x),entry)
        else:output=self.originals[path](x)
        if bootstrap:
            self.replay_input=x.detach().clone()
            self.real={name:value.detach().cpu().contiguous().clone() for name,value in
                       [('input',x),('weight',self.target.weight),('bias',self.target.bias),('output',output)]}
            if any(not self.torch.isfinite(value).all() for value in self.real.values()):raise ValueError('Nonfinite real target capture')
        return output

    def close(self):
        for path in self.targets:
            if 'forward' in self.fc_out[path].__dict__:del self.fc_out[path].forward
        for handle in self.handles:handle.remove()


def compare_capture(torch,a,b):
    if a.shape!=b.shape:raise ValueError('Capture shapes differ')
    a,b=a.contiguous(),b.contiguous()
    return compare_values(a.reshape(-1).tolist(),a.view(torch.int32).reshape(-1).tolist(),
                          b.reshape(-1).tolist(),b.view(torch.int32).reshape(-1).tolist())


def review(run):
    r=json.loads((run/'check/result.json').read_text())
    result=dict(numerical_acceptance='not_assessed',performance_measured=False,
                internal_kernel_identity=None,concurrency_validated=False)
    rc=1
    try:
        if r.get('probe_exit_code')!=0:raise ValueError('Model probe did not complete')
        paths=r['fc_out_paths'];calls=r['fc_out_calls']
        if TARGET not in paths or len(set(paths))!=len(paths):raise ValueError('Invalid model fc_out paths')
        targets=r.get('target_paths',[TARGET])
        if (not targets or len(set(targets))!=len(targets) or TARGET not in targets or not set(targets)<=set(paths)
                or (set(targets)!=set(paths) if r.get('all_fc_out',False) else targets!=[TARGET])):
            raise ValueError('Selected target paths do not match declared scope')
        for phase in PHASES:
            rows=[x for x in calls if x['phase']==phase]
            if len(rows)!=8*len(paths):raise ValueError('Wrong short-window module call count: '+phase)
            for path in paths:
                shapes=[x['input_shape'] for x in rows if x['module_path']==path]
                if shapes!=[[8,32,6144]]+[[8,1,6144]]*7:raise ValueError('Wrong prefill/decode structure')
        for phase in REPLAYS:
            rows=[x for x in calls if x['phase']==phase]
            if len(rows)!=1 or rows[0]['module_path']!=TARGET or rows[0]['input_shape']!=[8,1,6144]:
                raise ValueError('Wrong same-input replay structure')
        if len(calls)!=40*len(paths)+4:raise ValueError('Unexpected extra module calls')
        expected_counts={path:44 if path==TARGET else 40 for path in r['linear_paths']}
        if TARGET not in expected_counts or r['linear_entry_counts']!=expected_counts or r['linear_exit_counts']!=expected_counts:
            raise ValueError('Actual Linear entry/exit coverage differs')
        for x in calls:
            if x['selected']!=selected(x['phase'],x['module_path'],x['input_shape'],targets):raise ValueError('Selected scope mismatch')
            bootstrap=x['phase']=='reference' and x['module_path']==TARGET and x.get('bootstrap_default',False)
            if bootstrap and x['input_shape']!=[8,1,6144]:raise ValueError('Bootstrap must be a real decode call')
            if x['enabled_before'] or x['enabled_after'] or x['enabled_during']!=(x['selected'] or bootstrap):
                raise ValueError('Scope state mismatch')
        if sum(x.get('bootstrap_default',False) for x in calls)!=1:raise ValueError('Expected one Default bootstrap')
        if r['restored_state']!={'enabled':False,'tuning':False,'forward_restored':True}:
            raise ValueError('Model/global state not restored')
        native=[x for x in csv.reader((run/'rocblas-trace.log').read_text().splitlines()) if x]
        gemms=[x for x in native if x[0] in ('rocblas_sgemm','rocblas_gemm_ex')]
        decoded=[x for x in gemms if x[1:6]==['T','N','1536','8','6144']]
        expected=[x for x in calls if x['input_shape']==[8,1,6144]]
        if len(decoded)!=len(expected):raise ValueError('Native/model decode call count differs')
        for row,event in zip(decoded,expected):
            fixed=event['selected']
            if row[0]!=('rocblas_gemm_ex' if fixed else 'rocblas_sgemm'):raise ValueError('Default/selected native route differs')
            if fixed:
                if (len(row)!=25 or row[21:24]!=['1','8880','none'] or any(row[i]!='f32_r' for i in (8,11,15,18,20))
                        or row[9]!='6144' or row[12]!='6144' or row[16]!='1536' or row[19]!='1536' or row[17]!=row[14]):
                    raise ValueError('Fixed native request fields differ')
                a,b,c,alpha,beta=row[7],row[10],row[14],row[6],row[13]
            else:
                if len(row)!=15 or [row[8],row[10],row[13]]!=['6144','6144','1536']:raise ValueError('Default layout differs')
                a,b,c,alpha,beta=row[7],row[9],row[12],row[6],row[11]
            if (a,b,c)!=(event['a'],event['b'],event['c']) or float(alpha)!=1 or float(beta)!=1 or row[-1]!='atomics_allowed':
                raise ValueError('Native/model pointer/scalar/mode mismatch')
        fixed=[x for x in gemms if x[0]=='rocblas_gemm_ex' and (x[21]!='0' or x[22]!='0')]
        expected_fixed=14*len(targets)+2
        if len(fixed)!=expected_fixed or len([x for x in decoded if x[0]=='rocblas_gemm_ex'])!=expected_fixed:
            raise ValueError('Unexpected fixed request outside target decode/replay')
        replay=[x for x in expected if x['phase'] in REPLAYS]
        if len({(x['a'],x['b']) for x in replay})!=1:raise ValueError('Replay did not reuse the same weight/input pointers')
        result.update(serial_actual_model_routing='confirmed_at_API_level',selected_requests=expected_fixed,
                      decode_calls_checked=len(decoded),source_result_sha256=hashlib.sha256((run/'check/result.json').read_bytes()).hexdigest())
        if r.get('all_fc_out',False):result.update(all_fc_out_decode_routing='confirmed_at_API_level',selected_module_count=len(targets))
        rc=0
    except Exception as error:result['error']=str(error)
    result['review_exit_code']=rc;write_json(run/'route_review.json',result)
    print(json.dumps(result,indent=2));return rc


def probe(args):
    if args.out.exists():raise ValueError('Output directory must be new')
    args.out.mkdir(parents=True)
    all_fc_out=args.all_fc_out_proof is not None
    r=dict(purpose='actual baseline fc_out, B8/8-token diagnostic plus layer-0 same-input replay',
           numerical_acceptance='not_assessed',performance_measured=False,full_workload_tested=False,
           target=TARGET,all_fc_out=all_fc_out,load=LOAD,diagnostic_tokens=8,fc_out_calls=[],tuning=False,
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    scope=None;t=None;old_filename=None;records={};replays={};rc=1
    try:
        prior_path=args.isolation_proof/'check/result.json';prior=json.loads(prior_path.read_text())
        if prior.get('module_isolation_probe') is not True or prior['solution_requested']!=8880:raise ValueError('Require passed 8880 module-isolation proof')
        with tempfile.TemporaryDirectory() as d:
            copy=Path(d);(copy/'check').mkdir()
            for name in ('check/result.json','rocblas-trace.log'):shutil.copyfile(args.isolation_proof/name,copy/name)
            with contextlib.redirect_stdout(io.StringIO()):
                if review_isolation(copy)!=0:raise ValueError('Prior module-isolation native review failed')
        r['isolation_proof_sha256']=hashlib.sha256(prior_path.read_bytes()).hexdigest()
        model_proof=None
        if all_fc_out:
            path=args.all_fc_out_proof/'check/result.json';model_proof=json.loads(path.read_text())
            if (model_proof.get('all_fc_out',False) or model_proof['target']!=TARGET or model_proof['load']!=LOAD
                    or model_proof['diagnostic_tokens']!=8 or model_proof['isolation_proof_sha256']!=r['isolation_proof_sha256']
                    or model_proof['token_comparisons']['candidate_free']['full_window_equal'] is not True):
                raise ValueError('All-layer mode requires the successful single-layer B8/8-token proof')
            with tempfile.TemporaryDirectory() as d:
                copy=Path(d);(copy/'check').mkdir()
                for name in ('check/result.json','rocblas-trace.log'):shutil.copyfile(args.all_fc_out_proof/name,copy/name)
                with contextlib.redirect_stdout(io.StringIO()):
                    if review(copy)!=0:raise ValueError('Prior real single-layer native review failed')
            r['single_layer_proof_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        required={'PYTORCH_TUNABLEOP_TUNING':'0','PYTORCH_TUNABLEOP_ROCBLAS_ENABLED':'1','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED':'0',
                  'PYTORCH_TUNABLEOP_FILENAME':str(args.out.resolve()/'bootstrap.csv')}
        if any(os.environ.get(k)!=v for k,v in required.items()):raise ValueError('Required process-local Tunable settings differ')
        for key in ('PYTORCH_TUNABLEOP_ENABLED','ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT','DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT'):
            if key in os.environ:raise ValueError('Remove inherited override: '+key)
        contest.configure_runtime()
        import torch
        import torch.cuda.tunable as tunable
        t=tunable
        if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Initial route/search must be disabled')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':raise ValueError('Precision policy differs')
        if not str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'):raise ValueError('BLAS preference differs')
        if (torch.__version__,torch.version.git_version,torch.version.hip)!=(prior['torch'],prior['torch_git'],prior['hip']):raise ValueError('Software differs from proof')
        if str(torch.cuda.get_device_properties(0))!=prior['device']:raise ValueError('Device differs from proof')
        headers={name:(Path(torch.__file__).parent/'include/ATen/cuda/tunable'/name).read_text() for name in prior['installed_header_sha256']}
        if {name:hashlib.sha256(text.encode()).hexdigest() for name,text in headers.items()}!=prior['installed_header_sha256']:raise ValueError('Installed Tunable headers differ')
        entry=table_schema(headers,prior['observed_problem'],8880)
        old_filename=t.get_filename();t.write_file_on_exit(False)
        t.set_filename(str(args.out.resolve()/'bootstrap.csv'),insert_device_ordinal=False)
        r['current_phase']='model_load';write_json(args.out/'result.json',r);print('BEGIN model_load',flush=True)
        solution=contest.load_solution(ROOT/'baseline',ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
        print('END model_load',flush=True)
        if {p.dtype for p in solution.model.parameters()}!={torch.float32}:raise ValueError('Model parameters are not all FP32')
        load=next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['id']==LOAD)
        contest.validate_prefixes(solution.tokenizer,load['prefixes'],8,32)
        r.update(torch=torch.__version__,torch_git=torch.version.git_version,hip=torch.version.hip,device=prior['device'],
                 model_dir=str(solution.model_dir),table_entry=entry)
        source=Path(inspect.getfile(type(solution.model))).resolve()
        r.update(model_source=str(source),model_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 baseline_source_sha256=hashlib.sha256((ROOT/'baseline/solution.py').read_bytes()).hexdigest())
        scope=ModelScope(torch,t,solution.model,r,all_fc_out=all_fc_out)
        if model_proof is not None and any(r[key]!=model_proof[key] for key in ('model_source_sha256','baseline_source_sha256','fc_out_paths')):
            raise ValueError('Actual model/source differs from the prior single-layer proof')
        scope.install()
        for phase in PHASES:
            r['current_phase']=phase;scope.phase=phase;write_json(args.out/'result.json',r)
            print('BEGIN '+phase,flush=True)
            records[phase]=capture(solution,load['prefixes'],8,records['reference']['tokens'] if phase=='candidate_shared' else None)
            if phase=='reference':
                validators=dict(t.get_validators());r['validators']=validators
                if validators!=prior['validators'] or list(t.get_results()):raise ValueError('Live validators/results differ from private proof')
                r['loaded_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if any(name in line for name in ('librocblas','libhipblas','libtorch_hip'))})
                if r['loaded_libraries']!=prior['loaded_libraries']:raise ValueError('Loaded BLAS/Torch libraries differ from proof')
                declaration=Path('/opt/dtk-25.04/include/rocblas/internal/rocblas-functions.h').read_text()
                if not re.search(r'rocblas_status\s+rocblas_get_version_string\s*\(\s*char\s*\*\s*\w+\s*,\s*size_t\s+\w+\s*\)\s*;',declaration):
                    raise ValueError('Target version API declaration differs')
                version=C.CDLL('/opt/dtk-25.04/lib/librocblas.so.4.1').rocblas_get_version_string
                version.argtypes=[C.POINTER(C.c_char),C.c_size_t];version.restype=C.c_int
                buffer=C.create_string_buffer(1024);status=version(buffer,len(buffer))
                r['library_version']=buffer.value.decode()
                if status!=0 or r['library_version']!=prior['library_version']:raise ValueError('Actual rocBLAS version differs from proof')
                table=args.out/'fixed_candidate.csv'
                with table.open('w',newline='') as f:
                    writer=csv.writer(f,lineterminator='\n')
                    writer.writerows(['Validator',k,v] for k,v in sorted(validators.items()));writer.writerow(entry)
                r['table_read_success']=t.read_file(str(table))
                if not r['table_read_success'] or [list(x[:3]) for x in t.get_results()]!=[list(entry)]:raise ValueError('Fixed table loading/readback failed')
                torch.save(scope.real,args.out/'real_target.pt')
                r['real_target_sha256']=hashlib.sha256((args.out/'real_target.pt').read_bytes()).hexdigest()
            print('END '+phase,flush=True)
        with torch.inference_mode():
            for phase in REPLAYS:
                r['current_phase']=phase;scope.phase=phase;print('BEGIN '+phase,flush=True)
                replays[phase]=scope.target(scope.replay_input).detach().cpu().contiguous()
        r['real_replay_comparisons']={name:compare_capture(torch,replays['replay_default'],value) for name,value in replays.items()}
        r['real_replay_comparisons']['captured_output_vs_default']=compare_capture(torch,scope.real['output'],replays['replay_default'])
        r['real_replay_comparisons']['candidate_repeatability']=compare_capture(torch,replays['replay_candidate'],replays['replay_candidate_repeat'])
        if any(not x['finite'] for x in r['real_replay_comparisons'].values()):raise ValueError('Nonfinite real replay output')
        r['default_repeat_logits']=compare_capture(torch,records['reference']['logits'],records['default_repeat']['logits'])
        r['restored_logits']=compare_capture(torch,records['reference']['logits'],records['restored_default']['logits'])
        r['token_comparisons']={name:dict(same=int((value['tokens']==records['reference']['tokens']).sum()),total=64,
             full_window_equal=bool((value['tokens']==records['reference']['tokens']).all())) for name,value in records.items()}
        r['token_comparisons']['candidate_shared']['note']='Tokens are forced to reference history; not independent agreement'
        summary,first,details=build_reports({LOAD:{'free':records['reference']}},{LOAD:{'free':records['candidate_free'],'shared':records['candidate_shared']}},[load],5,False)
        write_json(args.out/'logits_summary.json',summary);write_json(args.out/'first_divergence.json',first);write_json(args.out/'shared_history_logits.json',details)
        r['probe_complete']=True;rc=0
    except Exception as error:r['error']=str(error)
    finally:
        if scope is not None:scope.close()
        if t is not None:
            t.enable(False)
            if old_filename is not None:t.set_filename(old_filename,insert_device_ordinal=False)
            r['restored_state']=dict(enabled=t.is_enabled(),tuning=t.tuning_is_enabled(),forward_restored=scope is not None and all('forward' not in scope.fc_out[path].__dict__ for path in scope.targets))
        if records:torch.save(records,args.out/'model_captures.pt')
        if replays:torch.save(replays,args.out/'real_replays.pt')
        r['probe_exit_code']=rc;write_json(args.out/'result.json',r)
        set_run_permissions(args.out)
    print(json.dumps(dict(output=str(args.out),exit_code=rc,error=r.get('error')),indent=2));return rc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--isolation-proof',type=Path);mode.add_argument('--review-run',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--all-fc-out-proof',type=Path,help='Passed single-layer model run; enable decode scopes for every actual fc_out')
    args=parser.parse_args()
    if args.review_run and args.all_fc_out_proof:parser.error('--all-fc-out-proof is only for an active probe')
    if args.review_run:return review(args.review_run)
    if args.out is None:parser.error('--out required')
    return probe(args)


if __name__=='__main__':raise SystemExit(main())
