"""PyTorch introspection without result-manager initialization, GEMM or tuning."""
import json, os, inspect
from pathlib import Path
names=('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING','PYTORCH_TUNABLEOP_FILENAME','PYTORCH_TUNABLEOP_ROCBLAS_ENABLED','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED','TORCH_BLAS_PREFER_CUBLASLT','DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT','ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH')
# This script must remain introspection-only even if invoked from a configured shell.
if os.environ.get('PYTORCH_TUNABLEOP_ENABLED')=='1':raise SystemExit('Refuse inherited TunableOp enable override; use a clean diagnostic process, not global shell changes.')
import torch
r=dict(torch=torch.__version__,torch_git=getattr(torch.version,'git_version',None),hip=torch.version.hip,environment={n:os.environ[n] for n in names if n in os.environ},precision=torch.get_float32_matmul_precision(),allow_tf32=torch.backends.cuda.matmul.allow_tf32)
def get(label,f):
 try:r[label]=dict(status='ok',value=f())
 except Exception as e:r[label]=dict(status='failed',error=repr(e))
get('preferred_blas',lambda:str(torch.backends.cuda.preferred_blas_library()))
import torch.cuda.tunable as t
r['python_api']={n:callable(getattr(t,n,None)) for n in ('enable','is_enabled','tuning_enable','tuning_is_enabled','get_results','get_validators','read_file','get_filename','write_file_on_exit')}
r['C_bindings']={n:hasattr(torch._C,n) for n in ('_cuda_tunableop_enable','_cuda_tunableop_is_enabled','_cuda_tunableop_tuning_enable','_cuda_tunableop_tuning_is_enabled','_cuda_tunableop_get_results','_cuda_tunableop_get_validators')}
get('enabled',t.is_enabled);get('tuning_enabled',t.tuning_is_enabled)
# get_results initializes the manager and may create an empty CSV even when disabled.
# Do not call it in this inventory tool; existing files can be read directly.
if r['enabled'].get('value') is False:
 get('validators',t.get_validators);get('results_filename',t.get_filename)
 r['existing_results']=dict(status='not_queried',reason='get_results may create an empty CSV during manager initialization; use explicit private-file diagnostics')
else:r['results_skipped']='TunableOp enabled or status unknown; do not initialize table manager.'
get('tunable_python_source',lambda:inspect.getsource(t))
get('device',lambda:str(torch.cuda.get_device_properties(0)))
try:r['loaded_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(x in line for x in ('librocblas','libhipblas','libtorch_hip'))})
except OSError as e:r['maps_error']=repr(e)
r['interpretation']='PT_VERSION-only validators or empty results may precede GEMM candidate registration. They do not prove backend absent/present. No get_results/read_file/setters or candidate execution; result-manager initialization is deliberately skipped.'
print(json.dumps(r,indent=2,default=str))
