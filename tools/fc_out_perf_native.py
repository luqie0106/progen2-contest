"""Native FP32 SGEMM/fixed-gemm_ex pair on one real saved input; no search."""
import ctypes as C
from pathlib import Path
import re

from fc_out_p0_enumerate_types import default_rocblas_int_abi


class NativePair:
    def __init__(self,torch,x,weight,bias,expected_version):
        self.torch,self.x,self.weight,self.bias=torch,x,weight,bias
        self.output=torch.empty((8,1536),device=x.device,dtype=torch.float32)
        self.bias_rows=bias.expand(8,-1)
        self.handle=None
        text='\n'.join(p.read_text() for p in Path('/opt/dtk-25.04/include/rocblas').resolve().rglob('*.h'))
        text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
        self.abi=default_rocblas_int_abi(text)
        declarations=[
            'rocblas_status rocblas_sgemm(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha, const float* A, rocblas_int lda, const float* B, rocblas_int ldb, const float* beta, float* C, rocblas_int ldc);',
            'rocblas_status rocblas_gemm_ex(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const void* alpha, const void* a, rocblas_datatype a_type, rocblas_int lda, const void* b, rocblas_datatype b_type, rocblas_int ldb, const void* beta, const void* c, rocblas_datatype c_type, rocblas_int ldc, void* d, rocblas_datatype d_type, rocblas_int ldd, rocblas_datatype compute_type, rocblas_gemm_algo algo, int32_t solution_index, uint32_t flags);',
            'rocblas_status rocblas_create_handle(rocblas_handle* handle);',
            'rocblas_status rocblas_destroy_handle(rocblas_handle handle);',
            'rocblas_status rocblas_get_version_string(char* buf, size_t len);']
        # Parameter identifiers need not match; types and argument order must.
        for declaration in declarations:
            name=re.search(r'rocblas_status\s+(\w+)\(',declaration).group(1)
            expected=re.search(r'\((.*)\)',declaration).group(1)
            actual=re.search(r'\b'+name+r'\s*\(([^)]*)\)\s*;',text,re.S)
            def types(arguments):
                return [re.sub(r'\s+','',re.sub(r'\b\w+\s*$','',part.strip())) for part in arguments.split(',')]
            if actual is None or types(actual.group(1))!=types(expected):raise ValueError('Target declaration differs: '+name)
        for function,second in [('rocblas_get_pointer_mode','rocblas_pointer_mode'),('rocblas_get_atomics_mode','rocblas_atomics_mode')]:
            if not re.search(function+r'\s*\(\s*rocblas_handle\s+\w+\s*,\s*'+second+r'\s*\*\s*\w+\s*\)',text):
                raise ValueError('Target declaration differs: '+function)
        if not re.search(r'rocblas_set_stream\s*\(\s*rocblas_handle\s+\w+\s*,\s*hipStream_t\s+\w+\s*\)',text):
            raise ValueError('Target stream declaration differs')
        def enum(name):
            values=set(re.findall(r'\b'+name+r'\s*=\s*(0[xX][0-9a-fA-F]+|[0-9]+)\b',text))
            if len(values)!=1:raise ValueError('No unique target enum: '+name)
            return int(values.pop(),0)
        self.lib=C.CDLL('/opt/dtk-25.04/lib/librocblas.so.4.1')
        def bind(name,args):
            f=getattr(self.lib,name);f.argtypes=args;f.restype=C.c_int;return f
        version=bind('rocblas_get_version_string',[C.POINTER(C.c_char),C.c_size_t])
        buffer=C.create_string_buffer(1024)
        if version(buffer,len(buffer))!=0 or buffer.value.decode()!=expected_version:raise ValueError('Runtime rocBLAS version differs')
        self.version=buffer.value.decode()
        create=bind('rocblas_create_handle',[C.POINTER(C.c_void_p)])
        self.destroy=bind('rocblas_destroy_handle',[C.c_void_p])
        handle=C.c_void_p()
        if create(C.byref(handle))!=0:raise ValueError('Cannot create private handle')
        self.handle=handle
        try:
            for name,wanted in [('rocblas_get_pointer_mode',enum('rocblas_pointer_mode_host')),
                                ('rocblas_get_atomics_mode',enum('rocblas_atomics_allowed'))]:
                value=C.c_int();get=bind(name,[C.c_void_p,C.POINTER(C.c_int)])
                if get(handle,C.byref(value))!=0 or value.value!=wanted:raise ValueError('Private handle mode differs: '+name)
            stream=bind('rocblas_set_stream',[C.c_void_p,C.c_void_p])
            if stream(handle,C.c_void_p(int(torch.cuda.current_stream().cuda_stream)))!=0:raise ValueError('Cannot bind current stream')
            op_a,op_b=enum('rocblas_operation_transpose'),enum('rocblas_operation_none')
            f32=enum('rocblas_datatype_f32_r');flags=enum('rocblas_gemm_flags_none');specified=enum('rocblas_gemm_algo_solution_index')
            self.alpha,self.beta=C.c_float(1),C.c_float(1)
            a,b,c=C.c_void_p(weight.data_ptr()),C.c_void_p(x.data_ptr()),C.c_void_p(self.output.data_ptr())
            self.sgemm=bind('rocblas_sgemm',[C.c_void_p,C.c_int,C.c_int,C.c_int32,C.c_int32,C.c_int32,C.c_void_p,C.c_void_p,C.c_int32,C.c_void_p,C.c_int32,C.c_void_p,C.c_void_p,C.c_int32])
            self.gemm_ex=bind('rocblas_gemm_ex',[C.c_void_p,C.c_int,C.c_int,C.c_int32,C.c_int32,C.c_int32,C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_void_p,C.c_int,C.c_int32,C.c_void_p,C.c_int,C.c_int32,C.c_int,C.c_int,C.c_int32,C.c_uint32])
            self.a_args=(handle,op_a,op_b,1536,8,6144,C.byref(self.alpha),a,6144,b,6144,C.byref(self.beta),c,1536)
            self.b_args=(handle,op_a,op_b,1536,8,6144,C.byref(self.alpha),a,f32,6144,b,f32,6144,C.byref(self.beta),c,f32,1536,c,f32,1536,f32,specified,8880,flags)
        except BaseException:
            self.close();raise

    def prepare(self):self.output.copy_(self.bias_rows)

    def launch(self,variant):
        if variant not in ('A','B'):raise ValueError('Native pair only supports A/B')
        status=self.sgemm(*self.a_args) if variant=='A' else self.gemm_ex(*self.b_args)
        if status!=0:raise RuntimeError(f'Native {variant} returned {status}; no fallback/retry')

    def close(self):
        if self.handle is not None:
            status=self.destroy(self.handle);self.handle=None
            if status!=0:raise RuntimeError('Native handle destruction failed')
