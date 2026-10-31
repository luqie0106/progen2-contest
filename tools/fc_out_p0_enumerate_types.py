"""DTK metadata-only f32 solution enumeration. No GEMM, Torch, tuning or algorithm selection.
Run only on target; verify declarations and explicit enum values from its own headers.
"""
import ctypes as C
import json,re,sys,os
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
 size=C.c_int32(0);rc=query(handle,f32,f32,f32,flags,None,C.byref(size));r['calls'].append(dict(stage='count',status=rc,count=size.value))
 if rc!=success or size.value<0:exit_code=1
 elif size.value==0:r['solution_indices']=[]
 else:
  capacity=size.value;array=(C.c_int32*capacity)();rc=query(handle,f32,f32,f32,flags,array,C.byref(size));r['calls'].append(dict(stage='list',status=rc,capacity=capacity,returned_size=size.value))
  if rc!=success or not 0<=size.value<=capacity:exit_code=1
  else:r['solution_indices']=list(array[:size.value])
finally:r['destroy_status']=destroy(handle)
if r['destroy_status']!=success:exit_code=1
r['limitations']='Indices are f32 type candidates on this target handle only; no true fc_out problem support established, no candidate run, no Tunable registration proved, no index portability.'
print(json.dumps(r,indent=2))
raise SystemExit(exit_code)
