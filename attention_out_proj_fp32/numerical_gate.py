"""At most eight inventory-derived candidates, real decode tensors, zero timing search."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def choose_indices(cases):
    common = sorted(set.intersection(*(set(row['indices']) for row in cases)))
    if len(common) <= 8:
        return common
    return [common[round(i*(len(common)-1)/7)] for i in range(8)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-run', type=Path, required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', candidates=[], observations=[], default_controls=[],
                  performance_measured=False, model_ab=False, acceptance='bitwise only; no tolerance')
    def save():
        (a.output / 'numerical.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    handle, lib = C.c_void_p(), None
    try:
        report['env'] = {k:v for k,v in os.environ.items() if any(s in k for s in ('ROCBLAS','TUNABLE','TF32','PROGEN_'))}
        for key in ('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING'):
            if os.environ.get(key,'0').lower() not in ('','0','false'):
                raise RuntimeError('Unexpected TunableOp environment; do not change Default to continue')
        inventory = json.loads(a.inventory.read_text())
        if inventory['status'] != 'enumerated_only' or len(inventory['cases']) != 24:
            raise ValueError('Incomplete P0 inventory')
        decode = [row for row in inventory['cases'] if row['key'][2] == 'decode']
        if len(decode) != 12 or any(row['count_status'] or row.get('list_status', 1) for row in decode):
            raise ValueError('Decode P0 failed')
        candidates = choose_indices(decode)
        if not candidates or any(index <= 0 for index in candidates):
            raise ValueError('No explicit positive solution indices')
        report.update(candidates=candidates,
                      selection='8 evenly spaced positions in sorted common P0 decode indices; not ranked by speed',
                      inventory_sha256=hashlib.sha256(a.inventory.read_bytes()).hexdigest(),
                      commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
        reviewed = json.loads((a.capture_run / 'manifest.json').read_text())
        if reviewed['commit'] != 'a3defa5412172da20d87212f4174069a2ee0965d':
            raise ValueError('Unexpected capture source')
        sample_rows = json.loads((a.capture_run / 'timing/sample_inventory.json').read_text())
        samples = {tuple(row['key']): row for row in sample_rows}
        rocm = Path('/opt/dtk')
        binary = a.output.resolve() / 'native_numerical.so'
        source = ROOT / 'attention_out_proj_fp32/native_numerical.cpp'
        command = [str(rocm/'bin/hipcc'), '-std=c++17', '-shared', '-fPIC', '-O2',
                   '-I'+str(rocm/'include'), str(source), '-L'+str(rocm/'lib'),
                   '-Wl,-rpath,'+str(rocm/'lib'), '-lrocblas', '-o', str(binary)]
        report['build_command'] = command
        report['source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (source, source.with_name('solution_inventory.cpp'))}
        with (a.output/'build.log').open('w') as log:
            build = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=90)
        report['build_returncode'] = build.returncode
        if build.returncode:
            raise RuntimeError('Build failed; no ABI fallback')
        report['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        import torch
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Target HIP environment required')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest':
            raise RuntimeError('Unexpected precision settings; do not change Default to continue')
        report.update(torch=torch.__version__, hip=torch.version.hip, tf32=False, precision='highest')
        lib = C.CDLL(str(binary))
        lib.outproj_inventory_create.argtypes = [C.c_void_p,C.POINTER(C.c_void_p)]
        lib.outproj_inventory_create.restype = C.c_int
        lib.outproj_inventory_destroy.argtypes = [C.c_void_p]
        lib.outproj_inventory_destroy.restype = C.c_int
        lib.outproj_numerical_call.argtypes = [C.c_void_p,C.c_int32,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int32]
        lib.outproj_numerical_call.restype = C.c_int
        status = lib.outproj_inventory_create(C.c_void_p(torch.cuda.current_stream().cuda_stream),C.byref(handle))
        report['create_status'] = status
        if status:
            raise RuntimeError('Handle initialization failed')
        def compare(y, ref):
            delta = (y-ref).abs()
            return dict(finite=bool(y.isfinite().all() & ref.isfinite().all()),
                        differing_elements=int((y.view(torch.int32)!=ref.view(torch.int32)).sum()),
                        max_abs=float(delta.max()),
                        max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()))
        deadline = time.monotonic()+120
        with torch.inference_mode():
            for case_index, row in enumerate(decode):
                if time.monotonic()>deadline:
                    raise RuntimeError('Numerical-stage 120-second budget exhausted')
                item = samples[tuple(row['key'])]
                payload = torch.load(a.capture_run/'timing'/item['tensor_file'],map_location='cuda:0',weights_only=True)
                x,w = payload['input'],payload['weight']
                if (x.dtype!=torch.float32 or w.dtype!=torch.float32 or payload['bias'] is not None
                        or tuple(w.shape)!=(1536,1536) or x.shape[-1]!=1536
                        or not x.is_contiguous() or not w.is_contiguous()):
                    raise ValueError('Unexpected real tensor')
                m = x.numel()//1536
                if m!=row['M'] or m not in (1,4,8):
                    raise ValueError('Unexpected decode M')
                ref = torch.nn.functional.linear(x,w,None)
                torch.cuda.synchronize()
                torch.save(ref,a.output/f'default_reference_{case_index:02d}.pt')
                if not bool(ref.isfinite().all()):
                    raise RuntimeError('Default reference is nonfinite')
                for repeat in range(2):
                    control = torch.nn.functional.linear(x,w,None)
                    report['default_controls'].append(dict(key=row['key'],repeat=repeat,**compare(control,ref)))
                    torch.save(control,a.output/f'default_control_{case_index:02d}_{repeat}.pt')
                for solution in candidates:
                    for repeat in range(3):
                        if time.monotonic()>deadline:
                            raise RuntimeError('Numerical-stage budget exhausted; no retry')
                        y = torch.empty_like(x)
                        status = lib.outproj_numerical_call(handle,m,C.c_void_p(w.data_ptr()),
                                                           C.c_void_p(x.data_ptr()),C.c_void_p(y.data_ptr()),solution)
                        torch.cuda.synchronize()
                        observed = dict(key=row['key'],solution=solution,repeat=repeat,status=status)
                        report['observations'].append(observed)
                        if status:
                            break  # never inspect uninitialized/unsupported output
                        name = f'candidate_{case_index:02d}_{solution}_{repeat}.pt'
                        torch.save(y,a.output/name)
                        observed.update(output=name,**compare(y,ref))
                        if not observed['finite'] or observed['differing_elements']:
                            break  # failed numerical gate; no timing or further repeats on this case
                    save()
                del payload,x,w,ref
        passed = []
        for solution in candidates:
            observations = [r for r in report['observations'] if r['solution']==solution]
            if len(observations)==36 and all(r['status']==0 and r.get('finite') and r.get('differing_elements')==0 for r in observations):
                passed.append(solution)
        report.update(status='numerical_only_complete',decode_bitwise_survivors=passed,
                      conclusion='NEED MORE EVIDENCE' if passed else 'NO-GO for these 8 candidates only; inventory not exhausted',
                      next='No automatic timing; review numerical artifacts first')
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        if handle.value and lib is not None:
            report['destroy_status'] = lib.outproj_inventory_destroy(handle)
        save()


if __name__=='__main__':
    main()
