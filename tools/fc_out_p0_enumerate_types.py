"""DTK metadata-only f32 type/problem solution queries. No GEMM, tuning or algorithm selection.
Run only on target; verify declarations and explicit enum values from its own headers.
"""
import ctypes as C
import json,re,sys,os,argparse,csv,shlex,hashlib
from pathlib import Path
def default_rocblas_int_abi(text):
    """Recognize only the reported DTK conditional, selecting its default LP64 arm.

    This is not a general C preprocessor and does not claim an ILP64 ABI.
    """
    if re.search(r"^[ \t]*#define[ \t]+rocblas_ILP64\b", text, re.M):
        raise SystemExit('Target headers define rocblas_ILP64; this LP64 probe cannot call that ABI')
    compact = re.sub(r"\s+", "", text)
    conditional = ('#ifdefined(rocblas_ILP64)typedefint64_trocblas_int;'
                   '#elsetypedefint32_trocblas_int;#endif')
    matched = compact.count(conditional)
    resolved = compact.replace(conditional, 'typedefint32_trocblas_int;')
    declarations = re.findall(r"typedef([^;{}]+)rocblas_int;", resolved)
    if not declarations or set(declarations) != {'int32_t'}:
        raise SystemExit('Unrecognized or conflicting rocblas_int declaration; stop without ABI call')
    return dict(rocblas_int_bits=32, recognized_default_LP64_blocks=matched,
                policy='Target header default LP64; probe does not define rocblas_ILP64')

def observed_fc_out_problem(run):
    """Read parameters only from one explicitly supplied successful capture."""
    trace = (run/'rocblas-trace.log').read_text()
    bench = (run/'rocblas-bench.log').read_text()
    dispatch = json.loads((run/'dispatch.json').read_text())
    lines = [r for r in csv.reader(trace.splitlines()) if r and r[0] == 'rocblas_sgemm']
    if len(lines) != 1 or len(lines[0]) != 15:
        raise SystemExit('Require exactly one captured rocblas_sgemm with all expected fields')
    keys = ('function','transA','transB','m','n','k','alpha','a_pointer','lda',
            'b_pointer','ldb','beta','c_pointer','ldc','atomics_mode')
    params = dict(zip(keys, lines[0]))
    for key in ('m','n','k','lda','ldb','ldc'):
        params[key] = int(params[key])
    for key in ('alpha','beta'):
        params[key] = float(params[key])
    if params['atomics_mode'] != 'atomics_allowed':
        raise SystemExit('Require captured atomics_allowed mode')
    expected = dict(transA='T', transB='N', m=1536, n=8, k=6144,
                    lda=6144, ldb=6144, ldc=1536, alpha=1., beta=1.)
    if any(params[k] != v for k,v in expected.items()):
        raise SystemExit('Captured call differs from the verified M=8 fc_out layout; stop')
    tokens = shlex.split(bench)
    options = dict(zip(tokens[1::2], tokens[2::2]))
    if options.get('-f') != 'gemm' or options.get('-r') != 'f32_r':
        raise SystemExit('Require captured f32 GEMM bench metadata')
    for flag,key in (('--transposeA','transA'),('--transposeB','transB'),('-m','m'),('-n','n'),('-k','k'),('--lda','lda'),('--ldb','ldb'),('--ldc','ldc'),('--alpha','alpha'),('--beta','beta')):
        value = options.get(flag)
        if value is None or (value != params[key] if key.startswith('trans') else float(value) != params[key]):
            raise SystemExit('Trace and bench metadata disagree: '+key)
    if (dispatch.get('dtype') != 'torch.float32' or dispatch.get('tunable_enabled') is not False
            or dispatch.get('tuning_enabled') is not False
            or dispatch.get('input_shape') != [8,6144]
            or dispatch.get('weight_shape') != [1536,6144]
            or dispatch.get('input_stride') != [6144,1]
            or dispatch.get('weight_stride') != [6144,1]):
        raise SystemExit('Capture does not establish the required FP32 non-tuned layout')
    hashes = {name: hashlib.sha256((run/name).read_bytes()).hexdigest()
              for name in ('rocblas-trace.log','rocblas-bench.log','dispatch.json')}
    return params, hashes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problem-run',type=Path,
                        help='Query problem support using this exact prior default-call directory; no GEMM executes')
    args=parser.parse_args()
    problem, capture_hashes = observed_fc_out_problem(args.problem_run) if args.problem_run else (None, None)
    root=Path('/opt/dtk-25.04')
    header_root=root/'include/rocblas'
    if not header_root.exists():raise SystemExit('Target rocBLAS include directory missing')
    # Only the target's headers define ABI constants; no AMD numeric constants embedded.
    headers={str(p):p.read_text(errors='replace') for p in sorted(header_root.resolve().rglob('*.h')) if p.is_file()}
    text='\n'.join(headers.values())
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
    compact=re.sub(r'\s+','',text)
    expected=[
     'rocblas_status rocblas_create_handle(rocblas_handle* handle);',
     'rocblas_status rocblas_destroy_handle(rocblas_handle handle);',
     'rocblas_status rocblas_get_version_string(char* buf, size_t len);',
     'rocblas_status rocblas_gemm_ex_get_solutions_by_type(rocblas_handle handle, rocblas_datatype input_type, rocblas_datatype output_type, rocblas_datatype compute_type, uint32_t flags, rocblas_int* list_array, rocblas_int* list_size);'
    ]
    if problem:
     expected.append('rocblas_status rocblas_gemm_ex_get_solutions(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const void* alpha, const void* a, rocblas_datatype a_type, rocblas_int lda, const void* b, rocblas_datatype b_type, rocblas_int ldb, const void* beta, const void* c, rocblas_datatype c_type, rocblas_int ldc, void* d, rocblas_datatype d_type, rocblas_int ldd, rocblas_datatype compute_type, rocblas_gemm_algo algo, uint32_t flags, rocblas_int* list_array, rocblas_int* list_size);')
     if not re.search(r'rocblas_status\s+rocblas_get_atomics_mode\s*\(\s*rocblas_handle\s+\w+\s*,\s*rocblas_atomics_mode\s*\*\s*\w+\s*\)\s*;',text):raise SystemExit('Target get_atomics_mode declaration mismatch')
     if not re.search(r'rocblas_status\s+rocblas_get_pointer_mode\s*\(\s*rocblas_handle\s+\w+\s*,\s*rocblas_pointer_mode\s*\*\s*\w+\s*\)\s*;',text):raise SystemExit('Target get_pointer_mode declaration mismatch')
    for declaration in expected:
     if re.sub(r'\s+','',declaration) not in compact:raise SystemExit('Target declaration mismatch: '+declaration)
    integer_abi=default_rocblas_int_abi(text)
    def enum(name):
     matches=set(re.findall(r'\b'+name+r'\s*=\s*(0[xX][0-9a-fA-F]+|[0-9]+)\b',text))
     if len(matches)!=1:raise SystemExit('No unique explicit target enum value: '+name)
     return int(matches.pop(),0)
    f32=enum('rocblas_datatype_f32_r');flags=enum('rocblas_gemm_flags_none');success=enum('rocblas_status_success')
    libpath=root/'lib/librocblas.so.4.1'
    lib=C.CDLL(str(libpath.resolve()))
    version=lib.rocblas_get_version_string;version.argtypes=[C.POINTER(C.c_char),C.c_size_t];version.restype=C.c_int
    create=lib.rocblas_create_handle;create.argtypes=[C.POINTER(C.c_void_p)];create.restype=C.c_int
    destroy=lib.rocblas_destroy_handle;destroy.argtypes=[C.c_void_p];destroy.restype=C.c_int
    query=lib.rocblas_gemm_ex_get_solutions_by_type
    query.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_uint32,C.POINTER(C.c_int32),C.POINTER(C.c_int32)];query.restype=C.c_int
    r=dict(purpose='metadata enumeration only; no problem-level validity or selected execution',library=str(libpath.resolve()),integer_abi=integer_abi,enum_values=dict(f32=f32,flags_none=flags,status_success=success),header_files=list(headers),device_visibility={k:os.environ[k] for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES') if k in os.environ},calls=[])
    buf=C.create_string_buffer(1024);rc=version(buf,len(buf));r['version_status']=rc;r['library_version']=buf.value.decode(errors='replace')
    handle=C.c_void_p();rc=create(C.byref(handle));r['create_status']=rc
    if rc!=success:
     print(json.dumps(r,indent=2));raise SystemExit(1)
    exit_code=0
    try:
     query_args=(handle,f32,f32,f32,flags)
     if problem:
      if os.environ.get('PYTORCH_TUNABLEOP_ENABLED')=='1':raise SystemExit('Refuse enabled TunableOp override')
      import torch
      import torch.cuda.tunable as t
      if t.is_enabled():raise SystemExit('Refuse enabled TunableOp')
      props=torch.cuda.get_device_properties(0)
      if 'gfx936' not in getattr(props,'gcnArchName',''):raise SystemExit('Require the verified gfx936 target')
      mode=lib.rocblas_get_pointer_mode;mode.argtypes=[C.c_void_p,C.POINTER(C.c_int)];mode.restype=C.c_int
      pointer_mode=C.c_int();mode_rc=mode(handle,C.byref(pointer_mode))
      if mode_rc!=success or pointer_mode.value!=enum('rocblas_pointer_mode_host'):raise SystemExit('Require host scalar pointer mode; no mode is changed')
      atomics=lib.rocblas_get_atomics_mode;atomics.argtypes=[C.c_void_p,C.POINTER(C.c_int)];atomics.restype=C.c_int
      atomics_mode=C.c_int();atomics_rc=atomics(handle,C.byref(atomics_mode))
      if atomics_rc!=success or atomics_mode.value!=enum('rocblas_atomics_allowed'):raise SystemExit('Require captured atomics_allowed; no atomics mode is changed')
      # Only allocate buffers; do not initialize, multiply or run a candidate.
      weight=torch.empty((1536,6144),device='cuda:0',dtype=torch.float32)
      x=torch.empty((8,6144),device='cuda:0',dtype=torch.float32)
      output=torch.empty((8,1536),device='cuda:0',dtype=torch.float32)
      alpha=C.c_float(problem['alpha']);beta=C.c_float(problem['beta'])
      op_a=enum('rocblas_operation_transpose');op_b=enum('rocblas_operation_none')
      algo=enum('rocblas_gemm_algo_standard')
      query=lib.rocblas_gemm_ex_get_solutions
      query.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int32,C.c_int32,C.c_int32,
        C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,
        C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,
        C.c_int,C.c_int,C.c_uint32,C.POINTER(C.c_int32),C.POINTER(C.c_int32)]
      query.restype=C.c_int
      query_args=(handle,op_a,op_b,problem['m'],problem['n'],problem['k'],
        C.byref(alpha),C.c_void_p(weight.data_ptr()),f32,problem['lda'],
        C.c_void_p(x.data_ptr()),f32,problem['ldb'],C.byref(beta),
        C.c_void_p(output.data_ptr()),f32,problem['ldc'],
        C.c_void_p(output.data_ptr()),f32,problem['ldc'],f32,algo,flags)
      r.update(purpose='metadata-only problem support query; no selected execution',
        capture=str(args.problem_run),capture_sha256=capture_hashes,observed_problem=problem,
        query_api='rocblas_gemm_ex_get_solutions',query_algo_name='rocblas_gemm_algo_standard',
        query_algo_value=algo,device=str(props),pointer_mode=pointer_mode.value,atomics_mode=atomics_mode.value,
        buffers='New contiguous FP32 buffers, C=D; data not initialized or evaluated',
        query_addresses=dict(a=hex(weight.data_ptr()),b=hex(x.data_ptr()),c=hex(output.data_ptr()),d=hex(output.data_ptr())))
     size=C.c_int32(0);rc=query(*query_args,None,C.byref(size));r['calls'].append(dict(stage='count',status=rc,count=size.value))
     if rc!=success or size.value<0:exit_code=1
     elif size.value==0:r['solution_indices']=[]
     else:
      capacity=size.value;array=(C.c_int32*capacity)();rc=query(*query_args,array,C.byref(size));r['calls'].append(dict(stage='list',status=rc,capacity=capacity,returned_size=size.value))
      if rc!=success or not 0<=size.value<=capacity:exit_code=1
      else:r['solution_indices']=list(array[:size.value])
    finally:r['destroy_status']=destroy(handle)
    if r['destroy_status']!=success:exit_code=1
    r['limitations']=('Problem query reports library metadata support for new buffers with the captured dimensions/layout/scalars, not execution, numeric equivalence, performance, default solution, or PyTorch Tunable adoption.' if problem else 'Indices are f32 type candidates on this target handle only; no true fc_out problem support established, no candidate run, no Tunable registration proved, no index portability.')
    print(json.dumps(r,indent=2))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
