"""Two fixed HIP kernels, real captured decode tensors, strict gate before timing."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from protocol import compare, decisions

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
    p.add_argument('--timing', action='store_true', help='Locked: separate evidence review and approval required')
    a = p.parse_args()
    if a.timing:
        p.error('Performance execution is locked pending separate evidence review and approval')
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=2, stage='preflight', completed=False, status='running', numerical=[], timings=[], model_installed=False,
                  gate='finite and bitwise equal; no tolerance', variants=['64 lanes x 4 rows', '256 lanes x 1 row'])

    def save():
        temporary = a.output/'report.json.tmp'
        temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temporary.replace(a.output/'report.json')

    save()
    rows = []
    try:
        source = Path(__file__).with_name('decode_gemv.hip')
        commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        report.update(commit=commit,source_sha256=digest(source),runner_sha256=digest(Path(__file__)),
                      support_sha256={name:digest(Path(__file__).with_name(name))
                                      for name in ('protocol.py','supervise.py','run.sh','frozen_protocol.json')})
        save()
        if subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True):
            raise RuntimeError('Commit sources first; output must be outside worktree')
        for key in ('HIPCC_COMPILE_FLAGS_APPEND','HIPCC_LINK_FLAGS_APPEND','CXXFLAGS','CFLAGS','CPPFLAGS','LDFLAGS'):
            if os.environ.get(key,'').strip():
                raise ValueError(f'Unexpected compiler flags environment: {key}')
        spec_path = Path(__file__).with_name('frozen_protocol.json')
        spec = json.loads(spec_path.read_text())
        manifest = a.capture_run/'manifest.json'
        inventory = a.capture_run/'timing/sample_inventory.json'
        if digest(manifest)!=spec['manifest_sha256'] or digest(inventory)!=spec['inventory_sha256']:
            raise ValueError('Frozen capture manifest/inventory hash mismatch')
        rows = validate_inventory(json.loads(inventory.read_text()))
        frozen = {tuple(s['key']):s for s in spec['samples']}
        for row in rows:
            expected = frozen[tuple(row['key'])]
            if any(row[k]!=expected[k] for k in ('index','M','N','K','tensor_file')):
                raise ValueError('Frozen sample mapping mismatch')
            if digest(a.capture_run/'timing'/row['tensor_file'])!=expected['sha256']:
                raise ValueError('Frozen capture tensor file hash mismatch')
        report.update(frozen_samples=spec['samples'],protocol_sha256=digest(spec_path),
                      capture_hashes_verified=True,performance_authorized=False,
                      survivor_unit=['M','variant'])
        save()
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
        if digest(source)!=spec['source_sha256']:
            raise ValueError('Frozen candidate source changed')
        report['support_sha256'] = {name:digest(Path(__file__).with_name(name))
                                    for name in ('protocol.py','supervise.py','run.sh','frozen_protocol.json')}
        report['environment'] = {k:v for k,v in os.environ.items()
                                 if k.startswith(('HIP','ROCM','HSA','ROCBLAS','PYTORCH','OMP','CXX','CC','LD_'))}
        report['compiler_version'] = subprocess.check_output([str(a.hip_root/'bin/hipcc'),'--version'],
                                                             text=True,timeout=10,stderr=subprocess.STDOUT)
        report['stage'] = 'compile'
        binary = a.output.resolve()/'decode_gemv.so'
        command = [str(a.hip_root/'bin/hipcc'), *spec['compile_options'], str(source), '-o', str(binary)]
        report['build_command'] = command
        report['compile_options'] = spec['compile_options']
        save()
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

        report['stage'] = 'numerical'
        save()
        deadline = time.monotonic()+120
        with torch.inference_mode():
            for index, row in enumerate(rows):
                if time.monotonic() > deadline:
                    raise TimeoutError('120 second numerical budget exhausted')
                x, w, path = load(row)
                ref = torch.nn.functional.linear(x,w)
                torch.cuda.synchronize()
                torch.save(ref, a.output/f'reference_{index:02d}.pt')
                for variant in (-1, 0, 1):
                    for repeat in range(3):
                        if time.monotonic()>deadline:
                            raise TimeoutError('Numerical 120-second soft budget exhausted')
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
            report['completed'] = True
            report['groups'] = decisions(report['numerical'],rows,True)
            report['survivors'] = [[g['m'],g['variant']] for g in report['groups'] if g['survivor']]
            report['status'] = 'numerical_failed' if any(g['candidate_numerical']=='failed' for g in report['groups']) else 'reference_unstable' if any(g['reference_control']=='failed' for g in report['groups']) else 'numerical_passed_pending_review'
            report['stage'] = 'finished'
    except BaseException as exc:
        report.update(status='timeout' if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)) else 'preflight_failed' if report['stage']=='preflight' else 'compile_failed' if report['stage']=='compile' else 'execution_failed', error=repr(exc), survivors=[])
        if rows:
            report['groups'] = decisions(report['numerical'],rows,False)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
