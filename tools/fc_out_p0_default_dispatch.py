"""Optional isolated M=8 FP32 call for BLAS logs; never enable TunableOp."""
import json, os
from pathlib import Path
if os.environ.get('PYTORCH_TUNABLEOP_ENABLED')=='1':raise SystemExit('Refuse enabled TunableOp override')
# Require an explicit process-local no-search guard before importing Torch.
if os.environ.get('PYTORCH_TUNABLEOP_TUNING')!='0':raise SystemExit('Require PYTORCH_TUNABLEOP_TUNING=0 for this diagnostic process')
for name in ('ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT','DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT'):
 if name in os.environ:raise SystemExit('Refuse preconfigured algorithm/path variable: '+name)
import torch
import torch.cuda.tunable as t
assert not t.is_enabled(), 'Refuse enabled TunableOp'
assert not t.tuning_is_enabled(), 'No-search guard did not take effect'
assert not torch.backends.cuda.matmul.allow_tf32
assert torch.get_float32_matmul_precision()=='highest'
assert str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'), 'Refuse different BLAS preference'
# CPU initialization avoids additional GPU GEMMs; exactly one Linear call below.
g=torch.Generator(device='cpu').manual_seed(20261031)
x=torch.randn((8,6144),generator=g,dtype=torch.float32).to('cuda:0')
w=torch.randn((1536,6144),generator=g,dtype=torch.float32).to('cuda:0')
b=torch.randn((1536,),generator=g,dtype=torch.float32).to('cuda:0')
with torch.inference_mode():
 y=torch.nn.functional.linear(x,w,b)
 torch.cuda.synchronize()
r=dict(purpose='one default fc_out-shaped call for source logs, not timing or solution test',torch=torch.__version__,hip=torch.version.hip,input_shape=list(x.shape),input_stride=list(x.stride()),weight_shape=list(w.shape),weight_stride=list(w.stride()),bias_shape=list(b.shape),output_shape=list(y.shape),dtype=str(y.dtype),tunable_enabled=t.is_enabled(),tuning_enabled=t.tuning_is_enabled())
r['loaded_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(z in line for z in ('librocblas','libhipblas','libtorch_hip'))})
r['limitations']='No candidate selected/enumerated; no solution ID or native BLAS parameters invented. Read actual library logs separately. No kernel trace, no GSU/Cijk_S proof from this output.'
print(json.dumps(r,indent=2))
