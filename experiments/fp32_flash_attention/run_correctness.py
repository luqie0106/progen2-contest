#!/usr/bin/env python3
"""Run only the frozen operator correctness stage, after resource/source checks."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import traceback

SCALE = float.fromhex('0x1.a20bd60185886p-4')
ATOL, RTOL, RMS_LIMIT = 5e-5, 5e-5, 1e-5
FIXTURES = ('gaussian_20261101', 'gaussian_20261102', 'zero_qk', 'near_uniform', 'large_logits')


@contextlib.contextmanager
def capture_log(path):
    """Capture Python and native/compiler stdout/stderr in the persistent log."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    with path.open('w') as log:
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                yield
        finally:
            log.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def cases():
    result = []
    for batch in (1, 4, 8):
        for length in (32, 512):
            for causal in (True, False):
                result.append(dict(batch=batch, q=length, kv=length, causal=causal))
        for length in ((32, 33, 64, 128, 256, 512, 513, 544, 575) if batch == 4
                       else (32, 33, 64, 128, 256, 512, 513, 544)):
            result.append(dict(batch=batch, q=1, kv=length, causal=False))
    return result


def describe(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), stride=list(t.stride()),
                contiguous=t.is_contiguous(), storage_offset=t.storage_offset())


def make_inputs(torch, case, fixture):
    b, length, total = case['batch'], case['q'], case['kv']
    q = torch.empty((b, length, 16, 96), device='cuda:0').permute(0, 2, 1, 3)
    if length > 1:
        k = torch.empty((b, length, 16, 96), device='cuda:0').permute(0, 2, 1, 3)
        storage = torch.full((b, length, 4608), float('nan'), device='cuda:0')
        v = storage[:, :, 1536:3072].view(b, length, 16, 96).permute(0, 2, 1, 3)
        assert q.stride() == k.stride() == (length*1536, 96, 1536, 1)
        assert v.stride() == (length*4608, 96, 4608, 1) and v.storage_offset() == 1536
    else:
        k = torch.empty((b, 16, total, 96), device='cuda:0')
        v = torch.empty_like(k)
        assert q.stride() == (1536, 96, 1536, 1)
        assert k.stride() == v.stride() == (16*total*96, total*96, 96, 1)
    seed = 20261102 if fixture == 'gaussian_20261102' else 20261101
    rng = torch.Generator(device='cuda:0').manual_seed(seed)
    for t in (q, k, v):
        t.copy_(torch.randn(t.shape, dtype=torch.float32, device=t.device, generator=rng))
    if fixture == 'zero_qk':
        q.zero_()
        k.zero_()
    elif fixture == 'near_uniform':
        q.mul_(1e-4).add_(0.1)
        k.mul_(1e-4).add_(0.1)
    elif fixture == 'large_logits':
        q.mul_(8.0)
        k.mul_(8.0)
    return q, k, v, seed


def metric_record(torch, output, reference):
    candidate = output.detach().cpu().to(torch.float64)
    ref = reference.detach().cpu().to(torch.float64)
    error = (candidate - ref).abs()
    relative = error / ref.abs().clamp_min(1e-3)
    tolerance_ratio = error / (ATOL + RTOL * ref.abs())
    def location(tensor):
        indices = []
        rest = int(tensor.argmax())
        for size in reversed(tensor.shape):
            indices.append(rest % size)
            rest //= size
        return tuple(reversed(indices))
    index = location(error)
    selected = ref.abs() >= 1e-3
    rms = float(((candidate-ref).square().mean()).sqrt())
    reference_rms = float(ref.square().mean().sqrt())
    return dict(max_abs_error=float(error.max()), max_rel_error_floor_1e_3=float(relative.max()),
                max_rel_error_ref_ge_1e_3=float(relative[selected].max()) if bool(selected.any()) else None,
                rms_error=rms, reference_rms=reference_rms,
                max_tolerance_ratio=float(tolerance_ratio.max()),
                rms_bound=RMS_LIMIT*max(1.0, reference_rms),
                worst_abs_index=list(index), worst_abs_candidate=float(candidate[index]),
                worst_abs_reference=float(ref[index]),
                worst_relative_index=list(location(relative)),
                worst_tolerance_ratio_index=list(location(tolerance_ratio)),
                elementwise_pass=bool((tolerance_ratio <= 1.0).all()),
                rms_pass=rms <= RMS_LIMIT*max(1.0, reference_rms))


def execute(repo, out, status):
    import probe_layout
    probe_layout.preflight(repo, out)
    # Verify installed vendor sources used in the reviewed compatibility analysis.
    installed = {
        'flash_attn/flash_attn_triton.py': 'fe75f94c04769e588f4028e2039e2fb202a1fe218f672c7672c01ab32aa93374',
        'triton/language/core.py': '9d79c7b6c068dac8a93d155161e41be9e5223af6f72ad02d0edd1f87c2367755',
        'triton/language/semantic.py': 'f82410d76f435e04550fc38cc527756204ade77ed0636516bf14175c8a2a6e47',
        'triton/backends/amd/compiler.py': '3e5573bb581fd89a4827ad3dbeda1f6d4e11ffd8b7896051ca4ffe32f6d414a1',
        'torch/nn/functional.py': '5c446342ade0531fc2a35583714f1ef74651a60d590881d1ed782b1273a6e9f4',
        'torch/nn/attention/__init__.py': '3e061239fdb5ec6c40b95e04e0a49326e7b7782d36d7c3168662593925ba93ec',
    }
    actual = {}
    for name, expected in installed.items():
        value = hashlib.sha256((Path('/opt/conda/lib/python3.10/site-packages') / name).read_bytes()).hexdigest()
        actual[name] = value
        if value != expected:
            raise RuntimeError('Reviewed installed source changed: ' + name)
    probe_layout.write(out, 'installed_hashes.json', actual)
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn import functional as F
    import triton
    from fp32_forward import forward
    if torch.version.hip != '6.1.25065' or torch.get_default_dtype() != torch.float32:
        raise RuntimeError('Unexpected HIP/default dtype')
    props = torch.cuda.get_device_properties(0)
    if 'gfx936' not in getattr(props, 'gcnArchName', ''):
        raise RuntimeError('Expected target gfx936')
    if SCALE != 1.0 / float(torch.sqrt(torch.tensor(96, dtype=torch.float32))):
        raise RuntimeError('Observed scale no longer agrees with upstream expression')
    config = dict(torch=torch.__version__, triton=triton.__version__, hip=torch.version.hip,
                  device=str(props), scale=SCALE, scale_hex=SCALE.hex(),
                  atol=ATOL, rtol=RTOL, rms_limit=RMS_LIMIT, fixtures=FIXTURES, cases=cases(),
                  num_warps=4, num_stages=1, block_m=16, block_n=32, padded_d=128,
                  input_precision='ieee', enable_fp_fusion=False, allow_flush_denorm=False,
                  tunableop_enabled=os.environ.get('PYTORCH_TUNABLEOP_ENABLED'),
                  tunableop_tuning=os.environ.get('PYTORCH_TUNABLEOP_TUNING'),
                  timing_run=False, model_loaded=False)
    probe_layout.write(out, 'config.json', config)
    completed = 0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for case in cases():
            for fixture in FIXTURES:
                active = dict(case, fixture=fixture, ordinal=completed)
                probe_layout.write(out, 'active_case.json', active)
                status['step'] = 'prepare_reference'
                q, k, v, seed = make_inputs(torch, case, fixture)
                originals = tuple(t.clone() for t in (q, k, v))
                reference = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=case['causal'], scale=SCALE)
                if not bool(torch.isfinite(reference).all()):
                    status.update(status='NUMERICAL_FAILURE', failing_case=active,
                                  reason='Reference Math SDPA is nonfinite; reference precision unchanged')
                    torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),reference=reference.cpu(),case=active),
                               out/'failure_tensors.pt')
                    return
                # NaN poison both candidate output allocations to catch missed stores.
                output = torch.full(reference.shape, float('nan'), dtype=torch.float32, device=q.device)
                repeat = torch.full_like(output, float('nan'))
                status['step'] = 'candidate_forward'
                forward(q, k, v, scale=SCALE, causal=case['causal'], out=output)
                forward(q, k, v, scale=SCALE, causal=case['causal'], out=repeat)
                torch.cuda.synchronize()
                status['step'] = 'error_metrics'
                record = dict(active, seed=seed, inputs={n:describe(t) for n,t in zip('qkv',(q,k,v))},
                              reference=describe(reference), output=describe(output),
                              reference_finite=True, output_finite=bool(torch.isfinite(output).all()),
                              repeat_finite=bool(torch.isfinite(repeat).all()),
                              repeat_equal=bool(torch.equal(output.view(torch.int32),repeat.view(torch.int32))),
                              inputs_unchanged=all(torch.equal(t.view(torch.int32),before.view(torch.int32))
                                                   for t,before in zip((q,k,v),originals)),
                              shape_dtype_stride_match=(output.shape==reference.shape and output.dtype==reference.dtype
                                                        and output.stride()==reference.stride()))
                if record['output_finite'] and record['repeat_finite']:
                    record.update(metric_record(torch,output,reference))
                record['passed'] = all(record.get(key,False) for key in (
                    'output_finite','repeat_finite','repeat_equal','inputs_unchanged',
                    'shape_dtype_stride_match','elementwise_pass','rms_pass'))
                with (out/'correctness.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                if not record['passed']:
                    status.update(status='NUMERICAL_FAILURE', correctness_passed=False,
                                  reason='First failing case; thresholds unchanged', failing_case=active)
                    torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),reference=reference.cpu(),
                                    output=output.cpu(),repeat=repeat.cpu(),case=active),out/'failure_tensors.pt')
                    return
                completed += 1
                status['completed_cases'] = completed
                print('PASS',completed,case,fixture,record['max_abs_error'],flush=True)
                del q,k,v,originals,reference,output,repeat
    assert completed == 185
    status.update(correctness_passed=True, completed_cases=completed,
                  step='complete',
                  reason='Frozen operator suite passed; performance and model validation not run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path('/root/progen2-contest'))
    args=parser.parse_args()
    repo=args.repo.resolve(strict=True)
    home=Path('/public/home/xdzs2026_b0651').resolve(strict=True)
    root=(repo/'data/fp32-flash-attention').resolve()
    if not repo.is_relative_to(home) or not root.is_relative_to(home):
        parser.error('Repository/artifacts must stay in persistent home')
    root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=Path(tempfile.mkdtemp(prefix=stamp+'-correctness-',dir=root))
    for name,child in [('TMPDIR','tmp'),('TRITON_CACHE_DIR','triton'),
                       ('TORCH_EXTENSIONS_DIR','extensions'),('XDG_CACHE_HOME','cache'),
                       ('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_DUMP_DIR','triton-dumps'),
                       ('CUDA_CACHE_PATH','cuda-cache'),('MIOPEN_CUSTOM_CACHE_DIR','miopen'),
                       ('MIOPEN_USER_DB_PATH','miopen-db')]:
        path=out/child
        path.mkdir()
        os.environ[name]=str(path)
    tempfile.tempdir=os.environ['TMPDIR']
    sys.dont_write_bytecode=True
    os.environ['PYTORCH_TUNABLEOP_ENABLED']='0'
    os.environ['PYTORCH_TUNABLEOP_TUNING']='0'
    bundle=Path(__file__).resolve().parent
    for name in ['run_correctness.py','fp32_forward.py','probe_layout.py','NUMERICAL_PROTOCOL.md']:
        shutil.copyfile(bundle/name,out/name)
    if (bundle/'handoff_identity.json').is_file():
        shutil.copyfile(bundle/'handoff_identity.json',out/'handoff_identity.json')
    (out/'source_manifest.json').write_text(json.dumps({
        name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in
        ['run_correctness.py','fp32_forward.py','probe_layout.py','NUMERICAL_PROTOCOL.md']},indent=2)+'\n')
    status=dict(status='INCOMPLETE',stage='operator_correctness',step='preflight',
                correctness_passed=False,completed_cases=0,timing_run=False)
    print('DIRECTORY='+str(out),flush=True)
    print('LOG='+str(out/'run.log'),flush=True)
    print('STAGE=operator_correctness; no performance measurement',flush=True)
    with capture_log(out/'run.log'):
        try:
            execute(repo,out,status)
        except Exception as exc:
            names={cls.__name__ for cls in type(exc).__mro__}
            compiler_message=any(token in str(exc) for token in
                                 ('PassManager::run failed','LLVM ERROR','failed to compile'))
            if status['step']=='candidate_forward' and (compiler_message or names.intersection(
                    {'CompilationError','CompileTimeAssertionFailure','OutOfResources','PTXASError'})):
                status['status']='COMPILATION_BLOCKED'
            status['reason']=str(exc)
            status['exception_type']=type(exc).__module__+'.'+type(exc).__name__
            traceback.print_exc()
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    archive=out.with_suffix('.tar.gz')
    with archive.open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for path in sorted(out.iterdir()):
            if path.is_file():
                tar.add(path,arcname=out.name+'/'+path.name)
    print('STATUS='+json.dumps(status))
    print('DIRECTORY='+str(out))
    print('ARCHIVE='+str(archive))
    print('ARCHIVE_SHA256='+hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
