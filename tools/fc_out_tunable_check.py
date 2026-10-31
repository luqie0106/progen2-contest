"""Isolated ROCm TunableOp route check for one proven index; no search/timing/model.
Review mode only reads the resulting native logs; numerical acceptance stays pending.
"""
import argparse
import csv
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from fc_out_solution_check import compare_values, make_synthetic_inputs


def scoped_linear_call(tunable, operation, entry):
    """Serial diagnostic scope only: the Tunable context is process-global."""
    entry['enabled_before']=tunable.is_enabled()
    if entry['enabled_before'] or tunable.tuning_is_enabled():
        raise ValueError('Module probe requires disabled route/search on entry')
    try:
        tunable.enable(True)
        entry['enabled_during']=tunable.is_enabled()
        if not entry['enabled_during'] or tunable.tuning_is_enabled():
            raise ValueError('Module scope route/search state mismatch')
        return operation()
    finally:
        tunable.enable(False)
        entry['enabled_after']=tunable.is_enabled()


class InjectedScopeError(RuntimeError):
    pass


def probe_linears(torch,tunable,weight,bias):
    """Distinct modules sharing parameters, hence identical shape/table keys."""
    peer=torch.nn.Linear(6144,1536,device='meta')
    peer.weight=torch.nn.Parameter(weight,requires_grad=False)
    peer.bias=torch.nn.Parameter(bias,requires_grad=False)

    class ScopedLinear(torch.nn.Module):
        def forward(self,x,entry,inject_error=False):
            if tuple(x.shape)!=(8,6144) or x.dtype!=torch.float32 or not x.is_contiguous():
                raise ValueError('Module scope probe only supports the proven M=8 FP32 layout')
            def operation():
                if inject_error:raise InjectedScopeError('Injected before Linear, no GEMM requested')
                return torch.nn.functional.linear(x,weight,bias)
            return scoped_linear_call(tunable,operation,entry)

    return ScopedLinear().eval(),peer.eval()


def native_control_evidence(run):
    path=run/'check/result.json';r=json.loads(path.read_text())
    index=r['solution_requested']
    params=r['observed_problem']
    expected=dict(transA='T',transB='N',m=1536,n=8,k=6144,lda=6144,ldb=6144,ldc=1536,alpha=1.,beta=1.,atomics_mode='atomics_allowed')
    if any(params.get(k)!=v for k,v in expected.items()):raise ValueError('Native proof is not the verified M=8 problem')
    native=[x for x in r['calls'] if x['api']=='rocblas_gemm_ex']
    pairs=[(x['algo'],x['solution_index']) for x in native]
    if (not r.get('api_requests_completed') or r.get('selected_request_count')!=2
            or pairs!=[(0,0),(0,0),(1,index),(1,index)]
            or any(x['status']!=0 for x in native)
            or any(not x['finite'] for x in r['comparisons'].values())):
        raise ValueError('Native fixed-index control did not complete successfully')
    rows=[x for x in csv.reader((run/'rocblas-trace.log').read_text().splitlines()) if x and x[0]=='rocblas_gemm_ex']
    if len(rows)!=4 or any(len(x)!=25 for x in rows) or [(int(x[21]),int(x[22])) for x in rows]!=pairs:
        raise ValueError('Native result and library request log disagree')
    return r,hashlib.sha256(path.read_bytes()).hexdigest()


def table_schema(headers,params,index):
    compact={k:re.sub(r'\s+','',re.sub(r'/\*.*?\*/|//[^\n]*','',v,flags=re.S)) for k,v in headers.items()}
    checks=[('TunableGemm.h','returnc10::str("GemmTunableOp_",TypeName<T>(T{}),"_",BlasOpToString(ALayout),BlasOpToString(BLayout));'),
            ('TunableGemm.h','TypeName(floatv){return"float";}'),
            ('GemmCommon.h','returnc10::str(transa,transb,"_",m,"_",n,"_",k);'),
            ('GemmCommon.h','caseBlasOp::N:return"N";'),('GemmCommon.h','caseBlasOp::T:return"T";'),
            ('GemmRocblas.h','c10::str("Gemm_Rocblas_",solutions[i])'),
            ('TunableGemm.h','PYTORCH_TUNABLEOP_ROCBLAS_ENABLED'),
            ('TunableGemm.h','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED')]
    for file,token in checks:
        if token not in compact[file]:raise ValueError('Unrecognized installed Tunable schema: '+file+' / '+token)
    op='GemmTunableOp_float_'+params['transA']+params['transB']
    key=params['transA'].lower()+params['transB'].lower()+f'_{params["m"]}_{params["n"]}_{params["k"]}'
    return op,key,'Gemm_Rocblas_'+str(index)


def review(run):
    r=json.loads((run/'check/result.json').read_text())
    result=dict(numerical_acceptance='not_assessed',internal_kernel_identity=None,
                full_model_isolation=None,performance_measured=False)
    exit_code=1
    try:
        if r.get('probe_exit_code')!=0:raise ValueError('Probe did not complete; inspect result.json/error first')
        isolation=r.get('module_isolation_probe',False)
        rows=[x for x in csv.reader((run/'rocblas-trace.log').read_text().splitlines())
              if x and x[0] in ('rocblas_sgemm','rocblas_gemm_ex')]
        labels=['reference','tunable_default','tunable_candidate','tunable_candidate_repeat','restored_default']
        expected=[False,True,True,True,False]
        sequence=['rocblas_sgemm','rocblas_sgemm','rocblas_gemm_ex','rocblas_gemm_ex','rocblas_sgemm']
        if isolation:
            labels=['reference','tunable_default','peer_before_candidate','tunable_candidate',
                    'peer_between_candidates','tunable_candidate_repeat','peer_after_exception','restored_default']
            expected=[False,True,False,True,False,True,False,False]
            sequence=['rocblas_sgemm','rocblas_sgemm','rocblas_sgemm','rocblas_gemm_ex',
                      'rocblas_sgemm','rocblas_gemm_ex','rocblas_sgemm','rocblas_sgemm']
        if [x[0] for x in rows]!=sequence:
            raise ValueError('Unexpected native call sequence; table readback alone does not prove dispatch')
        params=r['observed_problem'];index=r['solution_requested'];phases=r['calls']
        if [x['label'] for x in phases]!=labels:
            raise ValueError('Unexpected probe phases')
        for row,phase in zip(rows,phases):
            if row[1:6]!=[params['transA'],params['transB'],str(params['m']),str(params['n']),str(params['k'])]:
                raise ValueError('Native parameters differ from captured problem')
            if row[0]=='rocblas_gemm_ex':
                if len(row)!=25 or int(row[21])!=1 or int(row[22])!=index or row[23] not in ('none','0') or any(row[k]!='f32_r' for k in (8,11,15,18,20)):
                    raise ValueError('Expected fixed rocBLAS candidate request not observed')
                a,b,c=row[7],row[10],row[14]
                if row[17]!=c or row[9]!=str(params['lda']) or row[12]!=str(params['ldb']) or row[16]!=str(params['ldc']) or row[19]!=str(params['ldc']):raise ValueError('Candidate layout/alias mismatch')
                alpha,beta=row[6],row[13]
            else:
                if len(row)!=15:raise ValueError('Incomplete SGEMM log')
                a,b,c=row[7],row[9],row[12];alpha,beta=row[6],row[11]
                if row[8]!=str(params['lda']) or row[10]!=str(params['ldb']) or row[13]!=str(params['ldc']):raise ValueError('SGEMM layout mismatch')
            if (a!=r['input_addresses']['weight'] or b!=r['input_addresses']['x'] or c!=phase['output_address']
                    or float(alpha)!=params['alpha'] or float(beta)!=params['beta'] or row[-1]!='atomics_allowed'):
                raise ValueError('Native pointers/scalars/mode differ from recorded phase')
        if [x['enabled_during'] for x in phases]!=expected or any(x['enabled_after'] for x in phases):raise ValueError('Scoped enable states did not restore')
        if isolation:
            if any(x['enabled_before'] for x in phases):raise ValueError('Module entered with Tunable enabled')
            if [x['module_path'] for x in phases]!=['probe.fc_out' if enabled else 'probe.same_shape_peer' for enabled in expected]:
                raise ValueError('Module route labels differ')
            fault=r['injected_exception']
            if (fault.get('caught')!='InjectedScopeError' or fault.get('enabled_before') is not False
                    or fault.get('enabled_during') is not True or fault.get('enabled_after') is not False):
                raise ValueError('Injected exception did not restore the module scope')
            if r.get('tuning') is not False:raise ValueError('Search must remain disabled')
            result['serial_same_shape_peer_isolation']='confirmed_at_API_level'
            result['injected_exception_restoration']='confirmed_before_GEMM_only'
        if any(not v['finite'] for v in r['comparisons'].values()):raise ValueError('Nonfinite output')
        result.update(Tunable_to_rocblas_fixed_request='confirmed',selected_requests=2,
                      disabled_call_route_restored='confirmed_at_API_level',native_sequence=[x[0] for x in rows],
                      source_result_sha256=hashlib.sha256((run/'check/result.json').read_bytes()).hexdigest(),
                      note='Native API routing confirmed; internal kernel/fallback, numerical acceptance and full-model module isolation remain unverified')
        exit_code=0
    except Exception as error:result['error']=str(error)
    result['review_exit_code']=exit_code
    (run/'route_review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return exit_code


def probe(args):
    if args.out.exists():raise SystemExit('Output must be a new directory')
    args.out.mkdir(parents=True)
    r=dict(purpose='one fixed TunableOp native-route check only',numerical_acceptance='not_assessed',
           tuning=False,performance_measured=False,full_model_tested=False,calls=[],comparisons={},
           native_route='pending_post_process_log_review',
           cache_state='validators/results persist until isolated process exit; no full in-process rollback claimed',
           git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    isolation=args.isolation_proof is not None
    if isolation:r['module_isolation_probe']=True
    t=None;torch=None;old=None;outputs={};exit_code=1
    try:
        proof,digest=native_control_evidence(args.api_control_run)
        if isolation:
            # Recheck the prior native route without changing its original files.
            import tempfile
            import shutil
            with tempfile.TemporaryDirectory() as temporary:
                copy=Path(temporary)/'proof';copy.mkdir();(copy/'check').mkdir()
                for name in ('check/result.json','rocblas-trace.log'):
                    shutil.copyfile(args.isolation_proof/name,copy/name)
                if review(copy)!=0:raise ValueError('Prior Tunable route proof did not pass native review')
            prior_path=args.isolation_proof/'check/result.json'
            prior=json.loads(prior_path.read_text())
            if prior['native_control_sha256']!=digest or prior['solution_requested']!=proof['solution_requested']:
                raise ValueError('Prior route proof is for a different native control')
            r['prior_route_sha256']=hashlib.sha256(prior_path.read_bytes()).hexdigest()
        params=proof['observed_problem'];index=proof['solution_requested']
        r.update(solution_requested=index,native_control_sha256=digest,observed_problem=params)
        required={'PYTORCH_TUNABLEOP_TUNING':'0','PYTORCH_TUNABLEOP_ROCBLAS_ENABLED':'1','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED':'0'}
        for key,value in required.items():
            if os.environ.get(key)!=value:raise ValueError('Require process-local '+key+'='+value)
        if os.environ.get('PYTORCH_TUNABLEOP_ENABLED')=='1':raise ValueError('Refuse global enable override')
        for key in ('ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT','DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT'):
            if key in os.environ:raise ValueError('Refuse path/algorithm override: '+key)
        private_initial=args.out.resolve()/'bootstrap.csv'
        if os.environ.get('PYTORCH_TUNABLEOP_FILENAME')!=str(private_initial):raise ValueError('Require private bootstrap filename before Torch import')
        import torch as module
        torch=module
        import torch.cuda.tunable as tunable
        t=tunable
        if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Require initially disabled route/search')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':raise ValueError('Precision differs; no flags changed')
        if not str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'):raise ValueError('BLAS preference differs')
        if (torch.__version__!=proof['torch'] or torch.version.hip!=proof['hip'] or torch.version.git_version!=proof['torch_git']):raise ValueError('Software differs from native proof')
        props=torch.cuda.get_device_properties(0)
        if 'gfx936' not in getattr(props,'gcnArchName',''):raise ValueError('Require gfx936')
        header_root=Path(torch.__file__).resolve().parent/'include/ATen/cuda/tunable'
        header_names=('TunableGemm.h','GemmCommon.h','GemmRocblas.h')
        headers={name:(header_root/name).read_text() for name in header_names}
        op,key,solution=table_schema(headers,params,index)
        r.update(torch=torch.__version__,torch_git=torch.version.git_version,hip=torch.version.hip,device=str(props),
                 installed_header_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in headers.items()},
                 table_entry=[op,key,solution],key_status='derived from observed parameters and installed source schema; actual use requires native logs')
        # Check the target version API declaration rather than assuming its ABI.
        declaration=(Path('/opt/dtk-25.04/include/rocblas/internal/rocblas-functions.h')).read_text()
        if not re.search(r'rocblas_status\s+rocblas_get_version_string\s*\(\s*char\s*\*\s*\w+\s*,\s*size_t\s+\w+\s*\)\s*;',declaration):raise ValueError('Target version declaration mismatch')
        lib=C.CDLL('/opt/dtk-25.04/lib/librocblas.so.4.1');version=lib.rocblas_get_version_string
        version.argtypes=[C.POINTER(C.c_char),C.c_size_t];version.restype=C.c_int
        buf=C.create_string_buffer(1024);rc=version(buf,len(buf));r['library_version']=buf.value.decode(errors='replace')
        if rc!=0 or r['library_version']!=proof['library_version']:raise ValueError('Runtime BLAS differs from proof')
        r['loaded_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(x in line for x in ('librocblas','libhipblas','libtorch_hip'))})
        rocblas_paths={str(Path(path).resolve()) for path in r['loaded_libraries'] if '/librocblas' in path}
        if rocblas_paths!={str(Path('/opt/dtk-25.04/lib/librocblas.so.4.1').resolve())}:raise ValueError('Loaded rocBLAS identity differs or is ambiguous; indices are not portable')
        old=(t.is_enabled(),t.tuning_is_enabled(),t.get_filename())
        t.write_file_on_exit(False)
        t.set_filename(str(private_initial),insert_device_ordinal=False)
        r['private_bootstrap_file']=str(private_initial)
        x,weight,bias=make_synthetic_inputs(torch,proof['seed'])
        r['input_addresses']=dict(x=hex(x.data_ptr()),weight=hex(weight.data_ptr()),bias=hex(bias.data_ptr()))
        if isolation:target,peer=probe_linears(torch,t,weight,bias)
        reference=None
        def perform(label,enabled):
            nonlocal reference
            entry=dict(label=label);r['calls'].append(entry);before=t.is_enabled()
            try:
                if isolation:
                    entry.update(enabled_before=before,module_path='probe.fc_out' if enabled else 'probe.same_shape_peer')
                    if before or t.tuning_is_enabled():raise ValueError('Non-target scope is not disabled')
                else:
                    t.enable(enabled);entry['enabled_during']=t.is_enabled()
                    if entry['enabled_during']!=enabled or t.tuning_is_enabled():raise ValueError('Route/search state mismatch')
                with torch.inference_mode():
                    if isolation:
                        if enabled:gpu=target(x,entry)
                        else:
                            entry['enabled_during']=t.is_enabled()
                            gpu=peer(x)
                        if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Module returned with route/search enabled')
                    else:gpu=torch.nn.functional.linear(x,weight,bias)
                    torch.cuda.synchronize()
                    entry['output_address']=hex(gpu.data_ptr())
                    cpu=gpu.detach().cpu().contiguous()
                    del gpu
                outputs[label]=cpu
                values=(cpu.reshape(-1).tolist(),cpu.view(torch.int32).reshape(-1).tolist())
                if reference is None:reference=values
                r['comparisons'][label]=compare_values(*reference,*values)
                if not r['comparisons'][label]['finite']:raise ValueError('Nonfinite output; stop')
                return values
            finally:
                t.enable(before);entry['enabled_after']=t.is_enabled()
        perform('reference',False)
        perform('tunable_default',True)
        validators=dict(t.get_validators());r['validators']=validators
        if validators.get('PT_VERSION')!=torch.__version__:raise ValueError('PT validator mismatch')
        if not validators.get('ROCBLAS_VERSION') or 'gfx936' not in validators.get('GCN_ARCH_NAME','') or 'HIPBLASLT_VERSION' in validators:
            raise ValueError('Expected rocBLAS-only validators not established by Default call')
        if list(t.get_results()):raise ValueError('Private bootstrap unexpectedly has cached selections')
        if any(',' in str(v) or '\n' in str(v) for pair in validators.items() for v in pair):raise ValueError('Validator cannot be represented by target simple CSV reader')
        table=args.out/'fixed_candidate.csv'
        with table.open('w',newline='') as f:
            # Tunable's C++ getline reader retains CR in the final field.
            writer=csv.writer(f,lineterminator='\n')
            writer.writerows(['Validator',name,value] for name,value in sorted(validators.items()))
            writer.writerow([op,key,solution])  # No timing value: none was measured.
        r['private_table_sha256']=hashlib.sha256(table.read_bytes()).hexdigest()
        r['table_read_success']=t.read_file(str(table))
        if not r['table_read_success']:raise ValueError('Target rejected private fixed table')
        loaded=list(t.get_results());r['table_readback']=loaded
        if len(loaded)!=1 or list(loaded[0][:3])!=[op,key,solution]:raise ValueError('Private table readback mismatch')
        if isolation:perform('peer_before_candidate',False)
        first=perform('tunable_candidate',True)
        if isolation:perform('peer_between_candidates',False)
        second=perform('tunable_candidate_repeat',True)
        r['comparisons']['candidate_repeatability']=compare_values(*first,*second)
        if isolation:
            fault={};r['injected_exception']=fault
            try:target(x,fault,inject_error=True)
            except InjectedScopeError:fault['caught']='InjectedScopeError'
            else:raise ValueError('Expected injected exception was not raised')
            if t.is_enabled() or t.tuning_is_enabled():raise ValueError('Exception left route/search enabled')
            perform('peer_after_exception',False)
        perform('restored_default',False)
        r['probe_complete']=True
        r['restoration_scope']='enable/tuning/filename only; results/validators retained until process exit, write-on-exit disabled'
        exit_code=0
    except Exception as error:r['error']=str(error)
    finally:
        if t is not None and old is not None:
            try:
                t.enable(old[0]);t.tuning_enable(old[1]);t.set_filename(old[2],insert_device_ordinal=False)
                r['restored_state']=dict(enabled=t.is_enabled(),tuning=t.tuning_is_enabled(),filename=t.get_filename())
            except Exception as error:r['restore_error']=str(error);exit_code=1
        if outputs and torch is not None:torch.save(outputs,args.out/'outputs.pt')
        r['probe_exit_code']=exit_code
        (args.out/'result.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.out),exit_code=exit_code,numerical_acceptance='not_assessed',error=r.get('error')),indent=2))
    return exit_code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--api-control-run',type=Path)
    group.add_argument('--review-run',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--isolation-proof',type=Path,help='Completed prior Tunable run; add serial same-shape module/exception checks')
    args=parser.parse_args()
    if args.review_run and args.isolation_proof:parser.error('--isolation-proof is only for an active probe')
    if args.review_run:return review(args.review_run)
    if args.out is None:parser.error('--out required for a probe')
    return probe(args)


if __name__=='__main__':
    raise SystemExit(main())
