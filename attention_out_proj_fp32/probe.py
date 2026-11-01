"""Bounded, observation-only P0/P1 probe; never installs a candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def layout(x):
    return dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype),
                device=str(x.device), contiguous=x.is_contiguous(),
                offset=x.storage_offset(), storage_bytes=x.untyped_storage().nbytes(),
                storage_ptr=x.untyped_storage().data_ptr())


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--submission', choices=['qk_joint_rope', 'qkv_fp32_optimized'], default='qk_joint_rope')
    p.add_argument('--model-dir', default=str(ROOT / 'progen2/checkpoints/progen2-medium'))
    p.add_argument('--tokenizer', default=str(ROOT / 'progen2/tokenizer.json'))
    p.add_argument('--repeat', type=int, default=12)
    p.add_argument('--mode', choices=['timing', 'trace'], default='timing')
    a = p.parse_args()
    if not 4 <= a.repeat <= 30:
        p.error('repeat must be 4..30 (bounded budget)')
    global torch
    contest.configure_runtime()
    import torch
    if not torch.cuda.is_available() or torch.version.hip is None:
        p.error('Requires real HIP/DCU PyTorch; CPU results are not a substitute')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    from torch.profiler import profile, ProfilerActivity, record_function
    meta = dict(commit=git('rev-parse', 'HEAD'), status=git('status', '--porcelain'),
                torch=torch.__version__, hip=torch.version.hip,
                device=torch.cuda.get_device_properties(0).__repr__(),
                env={k: v for k, v in os.environ.items() if any(s in k for s in
                     ('ROCBLAS', 'TUNABLE', 'TF32', 'PROGEN_', 'HIPBLAS'))},
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                precision=torch.get_float32_matmul_precision(), repeat=a.repeat,
                cpu_threads=torch.get_num_threads(),
                mode=a.mode, purpose='Default-only P0/P1; no solution search or candidate A/B')
    meta['tools'] = {name: shutil.which(name) for name in ('rocblas-bench', 'rocminfo', 'rocprof', 'nm')}
    meta['torch_path'] = torch.__file__
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2), encoding='utf-8')
    save('identity.json', meta)
    tracked = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    save('source_sha256.json', {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
                               for n in tracked if n and (ROOT / n).is_file()})
    meta['submission'] = a.submission
    save('identity.json', meta)
    solution = contest.load_solution(ROOT / a.submission, Path(a.model_dir),
                                     Path(a.tokenizer), 'cuda:0')
    meta['solution_metadata'] = getattr(solution, 'metadata', None)
    save('identity.json', meta)
    selected = [(n, m) for n, m in solution.model.named_modules()
                if n in ('transformer.h.0.attn', 'transformer.h.13.attn', 'transformer.h.26.attn')]
    if len(selected) != 3:
        raise RuntimeError('Expected exact layer paths 0/13/26; inspect model before proceeding')
    samples, rows, handles, originals = {}, [], [], []
    state = dict(load=None, capture=True)
    for name, module in selected:
        original = module._merge_heads
        originals.append((module, original))
        def merge(self, x, *args, _fn=original, _name=name, **kwargs):
            phase = 'decode' if x.shape[-2] == 1 else 'prefill'
            key = (state['load'], _name, phase)
            with record_function('outproj_probe::merge::' + _name):
                y = _fn(x, *args, **kwargs)
            if state['capture'] and key not in samples:
                # Retain real tensors without copying/repacking strides.
                samples[key] = dict(source=x, input=y, module=self.out_proj)
                rows.append(dict(key=list(key), source=layout(x), merged=layout(y),
                                 shares_storage=x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr(),
                                 weight=layout(self.out_proj.weight), bias=None if self.out_proj.bias is None
                                 else layout(self.out_proj.bias)))
            return y
        module._merge_heads = MethodType(merge, module)
        # record_function scopes correlate actual installed Linear calls to device events.
        stack = []
        def before(m, args, _name=name, _stack=stack):
            scope = record_function('outproj_probe::linear::' + _name)
            scope.__enter__()
            _stack.append(scope)
        def after(m, args, result, _stack=stack):
            _stack.pop().__exit__(None, None, None)
        handles.extend([module.out_proj.register_forward_pre_hook(before),
                        module.out_proj.register_forward_hook(after)])
    loads = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    tokens = []
    try:
        for load in loads:
            state['load'] = load['id']
            solution.reset()
            generated = solution.generate(load['prefixes'], 2)
            tokens.append(dict(load=load['id'], generated=generated,
                               reference=[x[:2] for x in load['reference_outputs']]))
        save('default_short_tokens.json', tokens)
        save('layouts.json', rows)
        state['capture'] = False
        for load in loads if a.mode == 'trace' else []:
            state['load'] = load['id']
            solution.reset()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         record_shapes=True, profile_memory=True) as prof:
                solution.generate(load['prefixes'], 2)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(out / (load['id'] + '.json')))
        if len(samples) != 24:
            raise RuntimeError(f'Expected 4 loads x 3 layers x 2 phases, got {len(samples)}')
    finally:
        for h in handles:
            h.remove()
        for m, fn in originals:
            m._merge_heads = fn
    measurements, numerical, inventory = [], [], []
    with torch.inference_mode():
        for index, (key, s) in enumerate(samples.items()):
            x, source, linear = s['input'], s['source'], s['module']
            if x.dtype != torch.float32 or linear.weight.dtype != torch.float32:
                raise RuntimeError('FP32 only')
            torch.save(dict(source=source, input=x, weight=linear.weight, bias=linear.bias),
                       out / f'real_tensor_{index:02d}.pt')
            inventory.append(dict(index=index, key=list(key), M=x.numel() // x.shape[-1],
                                  N=linear.out_features, K=linear.in_features,
                                  tensor_file=f'real_tensor_{index:02d}.pt'))
            save('sample_inventory.json', inventory)
            merge_module = dict(selected)[key[1]]
            functions = {'merge': lambda: merge_module._merge_heads(source, 16, 96),
                         'linear': lambda: linear(x)}
            if a.mode == 'trace':
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                             record_shapes=True, profile_memory=True) as prof:
                    for operation, fn in functions.items():
                        with record_function('isolated::' + operation):
                            fn()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(out / f'isolated_{index:02d}.json'))
                continue
            reference = linear(x)
            # Numerical reductions launch kernels and synchronize. Keep them entirely
            # outside the timed sequence to avoid perturbing the next paired sample.
            for repeat in range(3):
                observed = linear(x)
                delta = (observed-reference).abs()
                differing = int((observed.view(torch.int32) != reference.view(torch.int32)).sum())
                finite = bool(observed.isfinite().all() & reference.isfinite().all())
                numerical.append(dict(key=list(key), repeat=repeat, finite=finite,
                                      differing_elements=differing, max_abs=float(delta.max()),
                                      max_rel=float((delta / reference.abs().clamp_min(torch.finfo(torch.float32).tiny)).max())))
                if differing or not finite:
                    torch.save(dict(reference=reference, observed=observed),
                               out / f'default_drift_{index:02d}_{repeat}.pt')
            save('default_numerical.json', numerical)
            for fn in functions.values():
                for _ in range(5):
                    fn()
            for r in range(a.repeat):
                # Alternating paired Default controls quantify drift; not candidate evidence.
                for label in (('A', 'B') if r % 2 == 0 else ('B', 'A')):
                    for operation, fn in functions.items():
                        torch.cuda.synchronize()
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        # Prime lazily initialized events outside the host interval.
                        start.record()
                        end.record()
                        end.synchronize()
                        start.record()
                        t0 = time.perf_counter_ns()
                        y = fn()
                        t1 = time.perf_counter_ns()
                        end.record()
                        end.synchronize()
                        t2 = time.perf_counter_ns()
                        row = dict(key=list(key), repeat=r, control=label, operation=operation,
                                   host_call_us=(t1-t0)/1000, synchronized_wall_us=(t2-t0)/1000,
                                   event_us=start.elapsed_time(end)*1000)
                        measurements.append(row)
                        del y
            save('microbenchmark.json', measurements)
    save('status.json', dict(conclusion='NEED MORE EVIDENCE', candidate_installed=False,
                            next='Review traces/budget before authorizing P0 solution enumeration',
                            missing=['solution inventory', 'candidate numerical gate', 'candidate short-window A/B']))


if __name__ == '__main__':
    main()
