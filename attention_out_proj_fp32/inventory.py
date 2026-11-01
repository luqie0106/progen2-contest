"""P0 read-only native ABI inventory. No GPU initialization/GEMM/tuning."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    info = dict(torch=torch.__version__, hip=torch.version.hip, torch_path=torch.__file__,
                purpose='Read-only ABI inventory; not supported-shape solution enumeration',
                tools={n: shutil.which(n) for n in ('nm', 'hipcc', 'c++', 'rocblas-bench', 'ldd')},
                libraries=[], headers=[], gpu_calls=False)
    root = Path(__file__).resolve().parents[1]
    info['commit'] = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    paths = set()
    maps = Path('/proc/self/maps')
    if maps.exists():
        for line in maps.read_text().splitlines():
            path = line.split()[-1]
            if path.startswith('/') and any(n in path.lower() for n in ('rocblas', 'hipblas', 'tensile')):
                paths.add(Path(path))
    prefixes = {Path('/opt/dtk'), Path('/opt/rocm'), Path(sys.prefix)}
    for variable in ('ROCM_PATH', 'ROCM_HOME', 'HIP_PATH'):
        if os.environ.get(variable):
            prefixes.add(Path(os.environ[variable]))
    for prefix in prefixes:
        for directory in (prefix / 'lib', prefix / 'lib64', prefix / 'rocblas/lib',
                          Path(torch.__file__).parent / 'lib'):
            if directory.is_dir():
                for pattern in ('librocblas.so*', 'libhipblas.so*', 'libhipblaslt.so*'):
                    paths.update(directory.glob(pattern))
    resolved = sorted({x.resolve() for x in paths if x.is_file()})
    for index, path in enumerate(resolved[:20]):
        row = dict(path=str(path))
        if info['tools']['nm']:
            try:
                result = subprocess.run([info['tools']['nm'], '-D', '--defined-only', str(path)],
                                        capture_output=True, text=True, timeout=20)
                symbols = [line for line in result.stdout.splitlines()
                           if any(s in line.lower() for s in ('get_solutions', 'gemm_ex', 'sgemm',
                                                              'create_handle', 'get_version', 'set_atomics',
                                                              'set_pointer', 'set_stream'))]
                row.update(returncode=result.returncode, relevant_symbols=symbols, stderr=result.stderr)
            except subprocess.TimeoutExpired:
                row['error'] = 'nm timeout; no retry'
        info['libraries'].append(row)
    headers = set()
    for prefix in prefixes:
        for directory in (prefix / 'include/rocblas', prefix / 'rocblas/include/rocblas',
                          prefix / 'include/hipblas'):
            if directory.is_dir():
                # rocblas.h includes declarations under internal/, notably beta
                # solution-query APIs and enum/type definitions.
                headers.update(directory.rglob('*.h'))
    for index, path in enumerate(sorted(headers)[:100]):
        if path.stat().st_size > 4 * 1024 * 1024:
            continue
        name = f'header_{index:03d}_{path.name}.gz'
        with gzip.open(a.output / name, 'wb') as stream:
            stream.write(path.read_bytes())
        info['headers'].append(dict(path=str(path), saved=name))
    (a.output / 'inventory.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(a.output)


if __name__ == '__main__':
    main()
