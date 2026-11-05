#!/usr/bin/env bash
# Invoked by the official launcher before public_test.py and all timed calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python - <<'PY'
import ctypes
import hashlib
import importlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path('src').resolve()))
for name in ('torch', 'triton', 'transformers', 'tokenizers', 'accelerate', 'numpy'):
    importlib.import_module(name)
    print('BUILD_DEPENDENCY', name, importlib.metadata.version(name), flush=True)

import torch
from torch.utils.cpp_extension import verify_ninja_availability
from hip_gemv.runtime import FLAGS, hip_root, library
from mlp_native.runtime import load_native

if not torch.version.hip or not torch.cuda.is_available():
    raise RuntimeError('Build requires HIP PyTorch and a visible DCU')
device = torch.device(os.environ.get('DEVICE', 'cuda:0'))
properties = torch.cuda.get_device_properties(device)
arch = properties.gcnArchName.split(':')[0]
if arch != 'gfx936':
    raise RuntimeError('Frozen HIP kernels target gfx936; actual architecture: ' + arch)
hipcc = hip_root() / 'bin' / 'hipcc'
print('BUILD_DEVICE', properties.name, arch, 'HIP', torch.version.hip, flush=True)
print('BUILD_HIPCC', hipcc, 'FLAGS', FLAGS, flush=True)
subprocess.run([str(hipcc), '--version'], check=True)
verify_ninja_availability()
subprocess.run(['ninja', '--version'], check=True)

def identity(label, path):
    path = Path(path).resolve()
    print(label, path, 'SHA256', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)

with torch.cuda.device(device):
    native = load_native()
    identity('BUILD_NATIVE', native.__file__)
    identity('BUILD_ROCBLAS', native.library())
    gemv = library()
    dll = ctypes.CDLL(gemv['path'])
    for symbol in ('w16_gemv', 'w16_gemv_tiled', 'w16_gemv_tiled_gelu', 'w16_gemv_q_rope',
                   'w16_gemv_tiled_bk', 'w16_gemv_splitk', 'w16_gemv_tiled_bk2', 'w16_gemv_joined'):
        getattr(dll, symbol)
    identity('BUILD_HIP_GEMV', gemv['path'])

# Import the packaged entry with no experiment packages on sys.path.
from solution import Solution
print('BUILD_ENTRY', Solution.__module__, flush=True)
print('BUILD_OK native extensions ready; Triton/Inductor specialize during initialization/warmup', flush=True)
PY
