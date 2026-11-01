"""Fixed native plans. Capability discovery/build belongs outside measured calls."""
import hashlib
import os
from pathlib import Path

BASE = '8a0d526b5f7ce49a30736d05c841aee093e30c01'
ROOT = Path(__file__).resolve().parents[1]


def load_native():
    import torch
    from torch.utils.cpp_extension import load, ROCM_HOME
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('HIP device required; no CPU substitute')
    # Explicit root, otherwise Torch's detected toolchain. Never guess a DTK version.
    root = Path(os.environ.get('MLP_NATIVE_DTK_ROOT') or ROCM_HOME or '/opt/rocm').resolve()
    header = root/'include/rocblas/rocblas.h'
    if not header.is_file():
        raise RuntimeError('Missing header: '+str(header))
    # Query is an extension API. Validate the installed declaration before calling
    # its runtime symbol; compiler typechecks all ordinary rocBLAS calls.
    import re
    headers = '\n'.join(p.read_text(errors='replace') for p in (root/'include/rocblas').rglob('*.h'))
    headers = re.sub(r'/\*.*?\*/|//[^\n]*', '', headers, flags=re.S)
    found = re.search(r'\brocblas_gemm_ex_get_solutions\s*\(([^)]*)\)\s*;', headers, re.S)
    types = ['rocblas_handle','rocblas_operation','rocblas_operation','rocblas_int','rocblas_int','rocblas_int',
             'constvoid*','constvoid*','rocblas_datatype','rocblas_int','constvoid*','rocblas_datatype',
             'rocblas_int','constvoid*','constvoid*','rocblas_datatype','rocblas_int','void*',
             'rocblas_datatype','rocblas_int','rocblas_datatype','rocblas_gemm_algo','uint32_t',
             'rocblas_int*','rocblas_int*']
    actual = [] if found is None else [re.sub(r'\s+', '', re.sub(r'\b\w+\s*$', '', a.strip()))
                                         for a in found.group(1).split(',')]
    if actual != types:
        raise RuntimeError('Missing or incompatible header declaration: rocblas_gemm_ex_get_solutions')
    source = ROOT/'mlp_native/native.cpp'
    name = 'progen_mlp_native_'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    library_dir = root/'lib'
    # Torch 2.4 hipify may emit a sibling file. Stage under the build cache so it
    # cannot alter the checkout or generate untracked source beside native.cpp.
    build = Path(os.environ.get('TORCH_EXTENSIONS_DIR',str(ROOT/'.cache/torch_extensions')))/name
    build.mkdir(parents=True,exist_ok=True)
    staged=build/'native.cu'
    if not staged.exists() or staged.read_bytes()!=source.read_bytes():
        staged.write_bytes(source.read_bytes())
    return load(name=name, sources=[str(staged)], build_directory=str(build), with_cuda=True,
                extra_cuda_cflags=['-O3','-std=c++17','-fno-fast-math'],
                extra_include_paths=[str(root/'include')],
                extra_cflags=['-O3','-std=c++17'],
                extra_ldflags=['-L'+str(library_dir), '-Wl,-rpath,'+str(library_dir), '-lrocblas','-ldl'],
                verbose=True)


def make_linear(original, routes, native):
    import torch
    class NativeLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight, self.bias = original.weight, original.bias
            self.plan = native.LinearPlan(self.weight, self.bias,
                                         {int(k): int(v) for k,v in routes.items()})
        def forward(self, x):
            return self.plan.forward(x)
    return NativeLinear().eval()


def install(model, plan, native):
    mlps = [m for m in model.modules() if type(m).__name__=='ProGenMLP']
    if len(mlps)!=27:
        raise ValueError('Expected actual medium model with 27 MLPs')
    for m in mlps:
        for role in ('fc_in','fc_out'):
            if any(v != -2 for v in plan[role].values()):
                setattr(m, role, make_linear(getattr(m,role), plan[role], native))
