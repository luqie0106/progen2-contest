"""Two fixed HIP kernels, real captured decode tensors, strict gate before timing."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_COMMIT = 'a3defa5412172da20d87212f4174069a2ee0965d'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_inventory(rows):
    decode = [r for r in rows if r['key'][2] == 'decode']
    expected = {(load, f'transformer.h.{layer}.attn', 'decode')
                for load in ('load1_b1_l32_g256', 'load2_b8_l32_g256',
                             'load3_b4_l32_g512', 'load4_b4_l512_g64')
                for layer in (0, 13, 26)}
    if len(decode) != 12 or {tuple(r['key']) for r in decode} != expected:
        raise ValueError('Expected exactly the 12 reviewed real decode samples')
    for r in decode:
        expected_m = 1 if r['key'][0].startswith('load1') else 8 if r['key'][0].startswith('load2') else 4
        if (r['M'], r['N'], r['K']) != (expected_m, 1536, 1536):
            raise ValueError('Unexpected shape')
        if Path(r['tensor_file']).name != r['tensor_file']:
            raise ValueError('Tensor file must be a basename')
    return decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--hip-root', type=Path, default=Path('/opt/dtk'))
    p.add_argument('--timing', action='store_true', help='Only time shapes passing every numerical sample')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', numerical=[], timings=[], model_installed=False,
                  gate='finite and bitwise equal; no tolerance', variants=['64 lanes x 4 rows', '256 lanes x 1 row'])

    def save():
        (a.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    save()
    try:
        import torch
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError('HIP GPU required; no CPU simulation')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest':
            raise RuntimeError('Unexpected precision settings; not modified by runner')
        for key in ('PYTORCH_TUNABLEOP_ENABLED', 'PYTORCH_TUNABLEOP_TUNING', 'ROCBLAS_LAYER'):
            if os.environ.get(key, '0').lower() not in ('', '0', 'false'):
                raise RuntimeError(f'Unexpected environment: {key}')
        torch.set_num_threads(1)
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True)
        if dirty:
            raise RuntimeError('Commit experiment sources before target execution; output must be outside worktree')
        manifest = a.capture_run/'manifest.json'
        if json.loads(manifest.read_text())['commit'] != CAPTURE_COMMIT:
            raise ValueError('Unexpected capture commit')
        inventory = a.capture_run/'timing/sample_inventory.json'
        rows = validate_inventory(json.loads(inventory.read_text()))
        source = Path(__file__).with_name('decode_gemv.hip')
        report.update(commit=commit, capture_commit=CAPTURE_COMMIT,
                      manifest_sha256=digest(manifest), inventory_sha256=digest(inventory),
                      source_sha256=digest(source), runner_sha256=digest(Path(__file__)),
                      torch=torch.__version__, hip=torch.version.hip,
                      device=torch.cuda.get_device_properties(0).__repr__(), cpu_threads=1,
                      precision=torch.get_float32_matmul_precision(), tf32=False)
        binary = a.output.resolve()/'decode_gemv.so'
        command = [str(a.hip_root/'bin/hipcc'), '-O2', '-std=c++17', '-shared', '-fPIC',
                   str(source), '-o', str(binary)]
        report['build_command'] = command
        with (a.output/'build.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=90)
        report['build_returncode'] = result.returncode
        if result.returncode:
            raise RuntimeError('HIP compile failed; no fallback')
        report['binary_sha256'] = digest(binary)
        lib = C.CDLL(str(binary))
        call = lib.decode_project
        call.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        call.restype = C.c_int
        stream = torch.cuda.current_stream()

        def native(m, variant, x, w, y):
            status = call(m, variant, x.data_ptr(), w.data_ptr(), y.data_ptr(), stream.cuda_stream)
            if status:
                raise RuntimeError(f'Native launch status {status}')

        def compare(observed, ref):
            delta = (observed-ref).abs()
            return dict(finite=bool(observed.isfinite().all() & ref.isfinite().all()),
                        differing_elements=int((observed.view(torch.int32) != ref.view(torch.int32)).sum()),
                        max_abs=float(delta.max()),
                        max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()))

        def load(row):
            path = a.capture_run/'timing'/row['tensor_file']
            payload = torch.load(path, map_location='cuda:0', weights_only=True)
            x, w = payload['input'], payload['weight']
            if (payload['bias'] is not None or tuple(x.shape) != (row['M'], 1, 1536)
                    or tuple(x.stride()) != (1536, 1536, 1) or tuple(w.shape) != (1536,1536)
                    or tuple(w.stride()) != (1536,1) or x.dtype != torch.float32 or w.dtype != torch.float32
                    or not x.is_contiguous() or not w.is_contiguous()):
                raise ValueError('Unexpected real tensor layout/dtype/bias')
            return x, w, path

        deadline = time.monotonic()+120
        with torch.inference_mode():
            for index, row in enumerate(rows):
                if time.monotonic() > deadline:
                    raise RuntimeError('120 second numerical budget exhausted')
                x, w, path = load(row)
                ref = torch.nn.functional.linear(x,w)
                torch.cuda.synchronize()
                torch.save(ref, a.output/f'reference_{index:02d}.pt')
                for variant in (-1, 0, 1):
                    for repeat in range(3):
                        y = torch.nn.functional.linear(x,w) if variant == -1 else torch.empty_like(x)
                        if variant != -1:
                            native(row['M'], variant, x,w,y)
                        torch.cuda.synchronize()
                        name = f'output_{index:02d}_{variant}_{repeat}.pt'
                        torch.save(y, a.output/name)
                        result = dict(key=row['key'], m=row['M'], variant=variant, repeat=repeat,
                                      input_sha256=digest(path), output=name, **compare(y,ref))
                        report['numerical'].append(result)
                        save()
                        if not result['finite'] or result['differing_elements']:
                            break
                del x,w,ref,y
            survivors = []
            for m in (1,4,8):
                for variant in (0,1):
                    tests = [r for r in report['numerical'] if r['m']==m and r['variant']==variant]
                    required = sum(r['M']==m for r in rows)*3
                    if len(tests)==required and all(r['finite'] and r['differing_elements']==0 for r in tests):
                        survivors.append([m,variant])
            report['survivors'] = survivors
            save()
            # Timing is explicitly optional and only follows the complete shape-level gate.
            if a.timing:
                deadline = time.monotonic()+60
                for index, row in enumerate(rows):
                    variants = [v for m,v in survivors if m==row['M']]
                    if not variants:
                        continue
                    x,w,_ = load(row)
                    for variant in variants:
                        y = torch.empty_like(x)
                        fns = [lambda: torch.nn.functional.linear(x,w),
                               lambda: native(row['M'],variant,x,w,y)]
                        # Preallocated-output ATen control separates allocation from native API cost.
                        control = torch.empty_like(x)
                        fns.append(lambda: torch.mm(x.view(row['M'],1536), w.t(), out=control.view(row['M'],1536)))
                        control_ref = torch.nn.functional.linear(x,w)
                        fns[2]()
                        control_check = compare(control, control_ref)
                        if not control_check['finite'] or control_check['differing_elements']:
                            torch.save(dict(reference=control_ref, observed=control),
                                       a.output/f'mm_control_failure_{index:02d}_{variant}.pt')
                            raise RuntimeError('Preallocated mm control failed bitwise gate; timing stopped')
                        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record(); end.record(); end.synchronize()
                        for fn in fns:
                            for _ in range(5): fn()
                        torch.cuda.synchronize()
                        for repeat in range(12):
                            order = (0,1,2) if repeat%2==0 else (2,1,0)
                            for method in order:
                                if time.monotonic()>deadline:
                                    raise RuntimeError('60 second timing budget exhausted')
                                torch.cuda.synchronize()
                                start.record()
                                t0 = time.perf_counter_ns()
                                output = fns[method]()
                                t1 = time.perf_counter_ns()
                                end.record(); end.synchronize()
                                t2 = time.perf_counter_ns()
                                report['timings'].append(dict(key=row['key'],variant=variant,repeat=repeat,
                                    method=('linear','native_preallocated','mm_preallocated')[method],
                                    host_call_us=(t1-t0)/1000, synchronized_wall_us=(t2-t0)/1000,
                                    event_us=start.elapsed_time(end)*1000))
                                del output
                        save()
            report['status'] = 'complete_isolated_only'
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
