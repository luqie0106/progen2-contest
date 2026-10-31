"""One native rocBLAS solution control/numerics check; no tuning or timing.
Synthetic independent M=8 inputs only. Not full-model R/A0/A1 or acceptance.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from fc_out_p0_enumerate_types import default_rocblas_int_abi, observed_fc_out_problem


def compare_values(reference, reference_bits, values, value_bits):
    if not (len(reference) == len(reference_bits) == len(values) == len(value_bits)):
        raise ValueError('Comparison lengths differ')
    finite = all(math.isfinite(x) for x in reference + values)
    differences = [abs(a-b) for a,b in zip(reference, values)] if finite else []
    return dict(elements=len(reference), finite=finite,
                bitwise_equal=reference_bits == value_bits,
                different_bits_elements=sum(a != b for a,b in zip(reference_bits,value_bits)),
                max_abs_error=max(differences, default=0.) if finite else None,
                max_rel_error=max((d/max(abs(a),1e-30) for a,d in zip(reference,differences)),default=0.) if finite else None,
                relative_error_denominator_floor=1e-30)


def make_synthetic_inputs(torch, seed):
    generator=torch.Generator(device='cpu').manual_seed(seed)
    x=torch.randn((8,6144),generator=generator,dtype=torch.float32).to('cuda:0')
    weight=(torch.randn((1536,6144),generator=generator,dtype=torch.float32)/math.sqrt(6144)).to('cuda:0')
    bias=torch.randn((1536,),generator=generator,dtype=torch.float32).to('cuda:0')
    return x,weight,bias


def load_reference_characterization(run):
    path=run/'check/result.json'
    evidence=json.loads(path.read_text())
    if (evidence.get('diagnostic_exit_code')!=0 or evidence.get('completed_repeats')!=8
            or evidence.get('requested_repeats')!=8 or evidence.get('candidate_executed') is not False
            or evidence.get('bitwise_stable_against_first') is not False
            or evidence.get('same_output_address') is not True
            or evidence.get('precision_policy_changed') is not False
            or evidence.get('tuning') is not False):
        raise ValueError('API-only mode requires the completed eight-call default-instability evidence')
    comparisons=evidence.get('comparisons',[])
    if len(comparisons)!=8 or any(x['against_first'].get('finite') is not True
            or x['against_first'].get('elements')!=12288 for x in comparisons):
        raise ValueError('Reference characterization is incomplete or nonfinite')
    return evidence,hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problem-run',type=Path,required=True)
    parser.add_argument('--solution',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--api-control-only',action='store_true',help='Execute one fixed candidate for API evidence only; never accept numerics')
    parser.add_argument('--reference-run',type=Path,help='Required completed eight-repeat evidence for API-only mode')
    args=parser.parse_args()
    if bool(args.reference_run)!=args.api_control_only:raise SystemExit('Use --api-control-only together with --reference-run, or neither')
    if args.out.exists():raise SystemExit('Output directory must be new; do not overwrite evidence')
    args.out.mkdir(parents=True)
    report=dict(purpose='single-solution API control and synthetic FP32 numerics; not performance',
                solution_requested=args.solution, calls=[], comparisons={},
                mode='api_control_only' if args.api_control_only else 'strict_numerics',
                selected_request_count=0,
                numerical_acceptance='not_assessed' if args.api_control_only else 'pending',
                adoption='API request/status and library logs only; internal kernel identity not captured',
                full_model_tested=False, tuning=False, performance_measured=False,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    exit_code=1
    handle=None
    destroy=None
    torch=None
    saved_outputs={}
    try:
        reference_evidence=None
        if args.api_control_only:
            reference_evidence,digest=load_reference_characterization(args.reference_run)
            report.update(reference_characterization_sha256=digest,reference_characterization=str(args.reference_run))
        proof_path=args.problem_run/'problem-solutions.json'
        proof=json.loads(proof_path.read_text())
        if not proof.get('calls') or any(x['status'] != 0 for x in proof['calls']):
            raise ValueError('Prior problem query did not succeed')
        if args.solution not in proof['solution_indices']:
            raise ValueError('Requested index not in this target problem query')
        params,capture_hashes=observed_fc_out_problem(Path(proof['capture']))
        if capture_hashes != proof['capture_sha256'] or params != proof['observed_problem']:
            raise ValueError('Problem proof/capture mismatch')
        report.update(problem_proof_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
                      capture_sha256=capture_hashes, observed_problem=params)
        if os.environ.get('PYTORCH_TUNABLEOP_TUNING') != '0':
            raise ValueError('Require process-local PYTORCH_TUNABLEOP_TUNING=0')
        if os.environ.get('PYTORCH_TUNABLEOP_ENABLED') == '1':
            raise ValueError('Refuse enabled TunableOp override')
        for name in ('ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT',
                     'DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT'):
            if name in os.environ:raise ValueError('Refuse inherited path/algorithm variable: '+name)
        import torch as torch_module
        torch=torch_module
        import torch.cuda.tunable as tunable
        if tunable.is_enabled() or tunable.tuning_is_enabled():raise ValueError('Require Tunable/search disabled')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':
            raise ValueError('Precision policy differs; no flags will be changed')
        if not str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'):
            raise ValueError('Require original BLAS preference')
        props=torch.cuda.get_device_properties(0)
        if 'gfx936' not in getattr(props,'gcnArchName',''):raise ValueError('Require gfx936')
        if reference_evidence is not None and any(reference_evidence.get(k)!=v for k,v in (('torch',torch.__version__),('torch_git',getattr(torch.version,'git_version',None)),('hip',torch.version.hip),('seed',20261031))):
            raise ValueError('Reference characterization comes from another software/input configuration')
        report.update(torch=torch.__version__,torch_git=getattr(torch.version,'git_version',None),
                      hip=torch.version.hip,device=str(props),input_kind='synthetic, fixed CPU generator seed; not checkpoint weights',seed=20261031)
        root=Path('/opt/dtk-25.04')
        text='\n'.join(p.read_text(errors='replace') for p in sorted((root/'include/rocblas').resolve().rglob('*.h')) if p.is_file())
        text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
        report['integer_abi']=default_rocblas_int_abi(text)
        compact=re.sub(r'\s+','',text)
        gemm_declaration='rocblas_status rocblas_gemm_ex(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const void* alpha, const void* a, rocblas_datatype a_type, rocblas_int lda, const void* b, rocblas_datatype b_type, rocblas_int ldb, const void* beta, const void* c, rocblas_datatype c_type, rocblas_int ldc, void* d, rocblas_datatype d_type, rocblas_int ldd, rocblas_datatype compute_type, rocblas_gemm_algo algo, int32_t solution_index, uint32_t flags);'
        if re.sub(r'\s+','',gemm_declaration) not in compact:raise ValueError('Target gemm_ex declaration mismatch')
        query_declaration='rocblas_status rocblas_gemm_ex_get_solutions(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const void* alpha, const void* a, rocblas_datatype a_type, rocblas_int lda, const void* b, rocblas_datatype b_type, rocblas_int ldb, const void* beta, const void* c, rocblas_datatype c_type, rocblas_int ldc, void* d, rocblas_datatype d_type, rocblas_int ldd, rocblas_datatype compute_type, rocblas_gemm_algo algo, uint32_t flags, rocblas_int* list_array, rocblas_int* list_size);'
        if re.sub(r'\s+','',query_declaration) not in compact:raise ValueError('Target query declaration mismatch')
        for declaration in ('rocblas_status rocblas_create_handle(rocblas_handle* handle);',
                            'rocblas_status rocblas_destroy_handle(rocblas_handle handle);',
                            'rocblas_status rocblas_get_version_string(char* buf, size_t len);'):
            if re.sub(r'\s+','',declaration) not in compact:raise ValueError('Target declaration mismatch: '+declaration)
        for function,second_type in (('rocblas_get_pointer_mode','rocblas_pointer_mode*'),
                                     ('rocblas_get_atomics_mode','rocblas_atomics_mode*'),
                                     ('rocblas_set_stream','hipStream_t')):
            pattern=r'rocblas_status\s+'+function+r'\s*\(\s*rocblas_handle\s+\w+\s*,\s*'+re.escape(second_type).replace(r'\*',r'\s*\*\s*')+r'\s*\w+\s*\)\s*;'
            if not re.search(pattern,text):raise ValueError('Target declaration mismatch: '+function)
        def enum(name):
            matches=set(re.findall(r'\b'+name+r'\s*=\s*(0[xX][0-9a-fA-F]+|[0-9]+)\b',text))
            if len(matches)!=1:raise ValueError('No unique explicit enum: '+name)
            return int(matches.pop(),0)
        success=enum('rocblas_status_success');f32=enum('rocblas_datatype_f32_r')
        flags=enum('rocblas_gemm_flags_none');standard=enum('rocblas_gemm_algo_standard')
        specified=enum('rocblas_gemm_algo_solution_index')
        op_a=enum('rocblas_operation_transpose');op_b=enum('rocblas_operation_none')
        lib=C.CDLL(str(root/'lib/librocblas.so.4.1'))
        version=lib.rocblas_get_version_string;version.argtypes=[C.POINTER(C.c_char),C.c_size_t];version.restype=C.c_int
        buf=C.create_string_buffer(1024);version_rc=version(buf,len(buf))
        report.update(library_version=buf.value.decode(errors='replace'),version_status=version_rc)
        if version_rc!=success or report['library_version']!=proof['library_version']:raise ValueError('Target library version differs from proof')
        create=lib.rocblas_create_handle;create.argtypes=[C.POINTER(C.c_void_p)];create.restype=C.c_int
        destroy=lib.rocblas_destroy_handle;destroy.argtypes=[C.c_void_p];destroy.restype=C.c_int
        handle=C.c_void_p();rc=create(C.byref(handle));report['create_status']=rc
        if rc!=success:handle=None;raise ValueError('Handle creation failed')
        for function,expected in (('rocblas_get_pointer_mode',enum('rocblas_pointer_mode_host')),
                                  ('rocblas_get_atomics_mode',enum('rocblas_atomics_allowed'))):
            get=getattr(lib,function);get.argtypes=[C.c_void_p,C.POINTER(C.c_int)];get.restype=C.c_int
            value=C.c_int();rc=get(handle,C.byref(value));report[function]=dict(status=rc,value=value.value)
            if rc!=success or value.value!=expected:raise ValueError('Handle mode differs; no mode is changed')
        set_stream=lib.rocblas_set_stream;set_stream.argtypes=[C.c_void_p,C.c_void_p];set_stream.restype=C.c_int
        stream=int(torch.cuda.current_stream(0).cuda_stream)
        report['stream']=stream;report['set_stream_status']=set_stream(handle,C.c_void_p(stream))
        if report['set_stream_status']!=success:raise ValueError('Cannot bind private handle to the Torch stream')
        gemm=lib.rocblas_gemm_ex
        prefix_types=[C.c_void_p,C.c_int,C.c_int,C.c_int32,C.c_int32,C.c_int32,
                      C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,
                      C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,C.c_int]
        gemm.argtypes=prefix_types+[C.c_int,C.c_int32,C.c_uint32];gemm.restype=C.c_int
        query=lib.rocblas_gemm_ex_get_solutions
        query.argtypes=prefix_types+[C.c_int,C.c_uint32,C.POINTER(C.c_int32),C.POINTER(C.c_int32)];query.restype=C.c_int
        x,weight,bias=make_synthetic_inputs(torch,report['seed'])
        alpha=C.c_float(params['alpha']);beta=C.c_float(params['beta'])
        def prefix(output):
            return (handle,op_a,op_b,params['m'],params['n'],params['k'],C.byref(alpha),
                    C.c_void_p(weight.data_ptr()),f32,params['lda'],C.c_void_p(x.data_ptr()),f32,params['ldb'],
                    C.byref(beta),C.c_void_p(output.data_ptr()),f32,params['ldc'],C.c_void_p(output.data_ptr()),f32,params['ldc'],f32)
        def capture(name,output):
            cpu=output.detach().cpu().contiguous();saved_outputs[name]=cpu
            return cpu.reshape(-1).tolist(),cpu.view(torch.int32).reshape(-1).tolist()
        with torch.inference_mode():
            reference=capture('reference',torch.nn.functional.linear(x,weight,bias))
            reference_repeat=capture('reference_repeat',torch.nn.functional.linear(x,weight,bias))
            report['calls'] += [dict(label='reference',api='torch.nn.functional.linear'),dict(label='reference_repeat',api='torch.nn.functional.linear')]
            report['comparisons']['reference_repeat']=compare_values(*reference,*reference_repeat)
            if not report['comparisons']['reference_repeat']['finite']:
                raise ValueError('Nonfinite reference; candidate not executed')
            if not report['comparisons']['reference_repeat']['bitwise_equal'] and not args.api_control_only:
                raise ValueError('Reference is not bitwise stable; candidate not executed')
            candidate_output=torch.empty((8,1536),device='cuda:0',dtype=torch.float32)
            size=C.c_int32(0);rc=query(*prefix(candidate_output),standard,flags,None,C.byref(size))
            report['fresh_support_count']=dict(status=rc,count=size.value)
            if rc!=success or size.value<=0:raise ValueError('Fresh-buffer problem support query failed')
            capacity=size.value;indices=(C.c_int32*capacity)()
            rc=query(*prefix(candidate_output),standard,flags,indices,C.byref(size))
            report['fresh_support_list']=dict(status=rc,capacity=capacity,returned_size=size.value)
            if rc!=success or not 0<=size.value<=capacity:raise ValueError('Fresh-buffer solution list query failed')
            report['fresh_solution_indices']=list(indices[:size.value])
            if args.solution not in report['fresh_solution_indices']:raise ValueError('Candidate not supported for these actual buffers')
            def execute(label,algo,index,output):
                output.copy_(bias.expand(8,-1))
                torch.cuda.synchronize()
                if algo==specified:report['selected_request_count']+=1
                rc=gemm(*prefix(output),algo,index,flags)
                report['calls'].append(dict(label=label,api='rocblas_gemm_ex',algo=algo,solution_index=index,
                                            flags=flags,status=rc,c_equals_d=True,initialization='bias.expand copy',
                                            a=hex(weight.data_ptr()),b=hex(x.data_ptr()),c=hex(output.data_ptr())))
                if rc!=success:raise ValueError(label+' API returned failure; no fallback')
                torch.cuda.synchronize()
                values=capture(label,output)
                report['comparisons'][label]=compare_values(*reference,*values)
                if not report['comparisons'][label]['finite']:
                    raise ValueError(label+' produced nonfinite output; stop')
                if not report['comparisons'][label]['bitwise_equal'] and not args.api_control_only:
                    raise ValueError(label+' differs from reference; stop without alternate candidate or looser tolerance')
                return values
            # Same C/D address and identical bias reset for default and selected calls.
            native_default=execute('native_default',standard,0,candidate_output)
            native_default_repeat=execute('native_default_repeat',standard,0,candidate_output)
            native_candidate=execute('native_candidate',specified,args.solution,candidate_output)
            native_candidate_repeat=execute('native_candidate_repeat',specified,args.solution,candidate_output)
            report['comparisons']['native_default_repeatability']=compare_values(*native_default,*native_default_repeat)
            report['comparisons']['native_candidate_repeatability']=compare_values(*native_candidate,*native_candidate_repeat)
            report['comparisons']['candidate_vs_native_default']=compare_values(*native_default,*native_candidate)
        report['api_requests_completed']=True
        report['strict_synthetic_check']='not_assessed' if args.api_control_only else 'passed'
        report['numerical_acceptance']='not_assessed' if args.api_control_only else 'synthetic_only_passed'
        report['next_gate']='Review API logs and retained differences; kernel adoption, numerical acceptance, Tunable adoption and isolation remain separate gates'
        exit_code=0
    except Exception as error:
        report['error']=str(error)
        report['strict_synthetic_check']='not_assessed' if args.api_control_only else 'not_passed'
        if not args.api_control_only:report['numerical_acceptance']='not_passed'
    finally:
        if handle is not None and destroy is not None:
            report['destroy_status']=destroy(handle)
            if report['destroy_status']!=success:exit_code=1
        if saved_outputs and torch is not None:torch.save(saved_outputs,args.out/'outputs.pt')
        (args.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.out),exit_code=exit_code,mode=report['mode'],api_requests_completed=report.get('api_requests_completed',False),numerical_acceptance=report['numerical_acceptance'],result=report.get('strict_synthetic_check'),error=report.get('error')),indent=2))
    raise SystemExit(exit_code)


if __name__=='__main__':
    main()
