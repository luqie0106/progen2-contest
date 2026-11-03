"""Record actual capabilities; upstream API presence is never inferred."""
import ctypes
import os
from pathlib import Path
import platform
import sys
from mlp_native_common import sha


def launch_environment(parent):
    """Freeze the experimental default before Torch import, never per call."""
    child = dict(parent)
    child.update(PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
    return child


def environment(torch):
    record=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
                torch_git=torch.version.git_version,hip=torch.version.hip,
                torch_config=torch.__config__.show(),device=None,arch=None,
                precision=dict(allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                               matmul_precision=torch.get_float32_matmul_precision()),
                env={k:v for k,v in os.environ.items() if k.startswith(('HIP','ROCM','ROCBLAS','HSA','PROGEN',
                        'TORCH','PYTORCH','MLP_NATIVE','LD_','OMP','MKL'))})
    try:
        import torch.cuda.tunable as tunable
        record['tunable']=dict(binding=True,enabled=tunable.is_enabled(),tuning=tunable.tuning_is_enabled())
    except (ImportError,AttributeError,RuntimeError) as exc:
        record['tunable']=dict(binding=False,reason=type(exc).__name__+': '+str(exc))
    try:record['blas_preference']=str(torch.backends.cuda.preferred_blas_library())
    except (AttributeError,RuntimeError) as exc:record['blas_preference']='unavailable: '+str(exc)
    if torch.cuda.is_available():
        props=torch.cuda.get_device_properties(0)
        record.update(device=str(props),arch=getattr(props,'gcnArchName',None))
    if Path('/proc/self/maps').exists():
        libs=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                     if any(s in line for s in ('librocblas','libhipblas','libamdhip64','libtorch_hip'))
                     and line.split()[-1].startswith('/')})
        record['loaded_libraries']=[dict(path=p,sha256=sha(p)) for p in libs if Path(p).is_file()]
    from torch.utils.cpp_extension import ROCM_HOME
    root=Path(os.environ.get('MLP_NATIVE_DTK_ROOT') or ROCM_HOME or '/opt/rocm').resolve()
    record['dtk_root']=str(root)
    record['dtk_version_files']={str(p):p.read_text(errors='replace') for p in (root/'.info').glob('*version*') if p.is_file()}
    record['backend_inventory']={}
    for library,symbols in [('rocblas',['rocblas_sgemm','rocblas_gemm_ex','rocblas_gemm_ex_get_solutions']),
                            ('hipblas',['hipblasSgemm']),('hipblaslt',['hipblasLtCreate','hipblasLtMatmulAlgoGetHeuristic','hipblasLtMatmul'])]:
        paths=sorted((root/'lib').glob('lib'+library+'.so*'))
        item=dict(paths=[str(p) for p in paths],screened=library=='rocblas')
        if paths:
            try:
                lib=ctypes.CDLL(str(paths[0]));item['symbols']={s:hasattr(lib,s) for s in symbols}
            except OSError as exc:item['load_error']=str(exc)
        else:item['reason']='No library at detected DTK lib directory; other locations not ruled out'
        if library!='rocblas':item['screening_scope']='Inventory only; no candidate implementation in this experiment'
        record['backend_inventory'][library]=item
    return record


def require_runtime(torch,record, *, allow_rocblas_trace=False):
    if not torch.version.hip or not torch.cuda.is_available():raise RuntimeError('No real HIP/DCU runtime')
    if record['precision']!={'allow_tf32':False,'matmul_precision':'highest'}:
        raise RuntimeError('Require existing strict FP32 policy; flags are not silently changed')
    if not record['tunable'].get('binding'):
        raise RuntimeError('Cannot inspect TunableOp native binding: '+record['tunable'].get('reason','unknown'))
    if record['tunable'].get('enabled') or record['tunable'].get('tuning'):
        raise RuntimeError('Require TunableOp/search disabled; no per-module toggles')
    if any(os.environ.get(k) not in (None,'','0') for k in
           (('HIPBLASLT_LOG_LEVEL','TORCH_LOGS') if allow_rocblas_trace else
            ('ROCBLAS_LAYER','HIPBLASLT_LOG_LEVEL','TORCH_LOGS'))):
        raise RuntimeError('Disable diagnostic BLAS/Torch logging for measured process')
    for key in ('ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','HSA_TOOLS_LIB','ROCP_TOOL_LIB','ROCPROFILER_LIBRARY'):
        if os.environ.get(key):raise RuntimeError('Unreviewed dispatch/profiling override: '+key)
