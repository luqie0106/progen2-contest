"""Bounded P0 shape inventory on saved real tensors; no GEMM or timing search."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rocm-root', type=Path, default=Path('/opt/dtk'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', purpose='P0 supported-shape inventory only; no GEMM/candidate/tuning',
                  capture=str(a.capture_run.resolve()), cases=[], gemm_executed=False)
    def save():
        (a.output / 'inventory.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    handle = C.c_void_p()
    lib = None
    try:
        manifest = json.loads((a.capture_run / 'manifest.json').read_text())
        if manifest['commit'] != 'a3defa5412172da20d87212f4174069a2ee0965d' or manifest['status'] != 'captured_default_only':
            raise ValueError('Expected the reviewed original capture')
        items = json.loads((a.capture_run / 'timing/sample_inventory.json').read_text())
        if len(items) != 24:
            raise ValueError('Expected 24 reviewed samples')
        report['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        source = ROOT / 'attention_out_proj_fp32/solution_inventory.cpp'
        header_root = a.rocm_root / 'include/rocblas'
        report['installed_header_sha256'] = {
            str(path.relative_to(header_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(header_root.rglob('*.h')) if path.is_file()}
        binary = a.output.resolve() / 'solution_inventory.so'
        command = [str(a.rocm_root / 'bin/hipcc'), '-std=c++17', '-shared', '-fPIC', '-O2',
                   '-I' + str(a.rocm_root / 'include'), str(source),
                   '-L' + str(a.rocm_root / 'lib'), '-Wl,-rpath,' + str(a.rocm_root / 'lib'),
                   '-lrocblas', '-o', str(binary)]
        report.update(build_command=command, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        with (a.output / 'build.log').open('w') as log:
            built = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=90)
        report['build_returncode'] = built.returncode
        if built.returncode:
            raise RuntimeError('Native build failed; inspect build.log; no fallback ABI')
        report['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        import torch
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Requires target HIP/DCU')
        report.update(torch=torch.__version__, hip=torch.version.hip,
                      tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      precision=torch.get_float32_matmul_precision())
        lib = C.CDLL(str(binary))
        lib.outproj_inventory_create.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
        lib.outproj_inventory_create.restype = C.c_int
        lib.outproj_inventory_destroy.argtypes = [C.c_void_p]
        lib.outproj_inventory_destroy.restype = C.c_int
        lib.outproj_inventory_query.argtypes = [C.c_void_p, C.c_int32, C.c_void_p, C.c_void_p,
                                                C.c_void_p, C.POINTER(C.c_int32), C.POINTER(C.c_int32)]
        lib.outproj_inventory_query.restype = C.c_int
        status = lib.outproj_inventory_create(C.c_void_p(torch.cuda.current_stream().cuda_stream), C.byref(handle))
        report['create_status'] = status
        if status:
            raise RuntimeError('rocBLAS handle setup failed')
        deadline = time.monotonic() + 120
        for item in items:
            if time.monotonic() > deadline:
                raise RuntimeError('120-second query-stage budget exceeded; no retry')
            path = a.capture_run / 'timing' / item['tensor_file']
            payload = torch.load(path, map_location='cuda:0', weights_only=True)
            x, w = payload['input'], payload['weight']
            if (x.dtype != torch.float32 or w.dtype != torch.float32 or payload['bias'] is not None
                    or not x.is_contiguous() or not w.is_contiguous()
                    or tuple(w.shape) != (1536, 1536) or x.shape[-1] != 1536):
                raise ValueError('Unexpected real Attention tensor layout/dtype/bias')
            m = x.numel() // 1536
            if m != item['M']:
                raise ValueError('Real M differs from captured inventory')
            y = torch.empty_like(x)
            torch.cuda.synchronize()
            count = C.c_int32(0)
            args = (handle, m, C.c_void_p(w.data_ptr()), C.c_void_p(x.data_ptr()), C.c_void_p(y.data_ptr()))
            start = time.perf_counter_ns()
            status = lib.outproj_inventory_query(*args, None, C.byref(count))
            row = dict(key=item['key'], M=m, count_status=status, count=count.value,
                       shape=list(x.shape), stride=list(x.stride()),
                       count_query_host_us=(time.perf_counter_ns()-start)/1000)
            report['cases'].append(row)
            save()
            if status or not 0 <= count.value <= 8192:
                raise RuntimeError('Shape count query failed or exceeded 8192-index allocation cap')
            capacity = count.value
            indices = (C.c_int32 * capacity)()
            if capacity:
                start = time.perf_counter_ns()
                status = lib.outproj_inventory_query(*args, indices, C.byref(count))
                row.update(list_status=status, returned_count=count.value,
                           list_query_host_us=(time.perf_counter_ns()-start)/1000)
                if status or not 0 <= count.value <= capacity:
                    raise RuntimeError('Solution-list query failed or count changed beyond capacity')
            row['indices'] = list(indices)[:count.value]
            save()
            del payload, x, w, y
        report['status'] = 'enumerated_only'
        report['loaded_blas_maps'] = [line for line in Path('/proc/self/maps').read_text().splitlines()
                                      if any(s in line.lower() for s in ('rocblas', 'hipblas'))]
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        if handle.value and lib is not None:
            report['destroy_status'] = lib.outproj_inventory_destroy(handle)
        save()


if __name__ == '__main__':
    main()
