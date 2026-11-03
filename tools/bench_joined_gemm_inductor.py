#!/usr/bin/env python3
"""Phase-1: joined-projection GEMM quick screen — current F.linear vs Inductor max-autotune.

Loads the real ProGen2-medium weights, builds the joined [10752,1536] weight
(concat of grouped QKV [4608,1536] and MLP fc_in [6144,1536]), and benchmarks
the exact grouped `F.linear(x, W)` decode call for M=1/4/8 against
`torch.compile(..., mode="max-autotune")`.

Reports, per M: device latency (CUDA events, A/B interleaved), the actually
selected kernel names (from a CUDA profiler), numerical error, input/output
layout, HIP Graph capture/replay status, and whether compilation/autotune
completed before timing. No full-model generation, no new Profiler campaign.
"""
import argparse
import json
import statistics as S
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'progen2'))


def load_control():
    from cross_module_gemm.solution import Solution
    class Capture(Solution):
        decode_mode = 'eager'
        def _joined_projection(self, layer, x):
            if layer == 0:
                self.captured_input = x.detach().clone()
            return super()._joined_projection(layer, x)
    return Capture(str(ROOT/'progen2/checkpoints/progen2-medium'),
                   str(ROOT/'progen2/tokenizer.json'))


def compile_options():
    import torch._inductor as ind
    import torch._inductor.config as cfg
    supported = cfg.get_config_copy()
    # Explicit options, no mode preset that can silently re-enable cudagraphs.
    options = dict(ind.list_mode_options()['max-autotune'])
    options.update({'max_autotune': True, 'triton.cudagraphs': False})
    if 'force_same_precision' in supported:
        options['force_same_precision'] = True
    if 'allow_tf32' in supported:
        options['allow_tf32'] = False
    return options, {k: v for k, v in supported.items()
                     if any(t in k for t in ('autotune', 'tf32', 'precision', 'cudagraph'))}


def precision_state(torch):
    row = {}
    row['get_float32_matmul_precision'] = torch.get_float32_matmul_precision()
    for name in ('allow_tf32', 'allow_fp16_reduced_precision_reduction',
                 'allow_bf16_reduced_precision_reduction'):
        if hasattr(torch.backends.cuda.matmul, name):
            row['cuda.matmul.'+name] = getattr(torch.backends.cuda.matmul, name)
    return row


def inductor_state():
    row = {}
    try:
        import torch._inductor.config as cfg
        for name in ('max_autotune', 'max_autotune_gemm', 'allow_tf32',
                     'coordinate_descent_tuning', 'triton.autotune_pointwise'):
            v = getattr(cfg, name, None)
            if v is not None:
                row[name] = v
    except Exception as exc:  # pragma: no cover - inductor internals vary
        row['error'] = repr(exc)
    return row


def kernel_names(fn, args, torch):
    """Aggregate CUDA kernel names observed for one call path."""
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()
    names = {}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn(*args)
        torch.cuda.synchronize()
    for evt in prof.events():
        if evt.device_type == torch.profiler.DeviceType.CUDA:
            names[evt.name] = names.get(evt.name, 0) + 1
    return names


def measure(fn, args, torch, warmup, repeat):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeat):
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def compare(a, b, torch):
    layout = dict(baseline_stride=list(a.stride()), candidate_stride=list(b.stride()),
                  candidate_dtype=str(b.dtype), candidate_shape=list(b.shape))
    a = a.detach().float().contiguous()
    b = b.detach().float().contiguous()
    diff = (a - b).abs()
    rel = diff / a.abs().clamp_min(1e-30)
    return dict(**layout, shape=list(a.shape), dtype=str(a.dtype), stride=list(a.stride()),
                max_abs_error=float(diff.max()),
                max_rel_error=float(rel.max()),
                allclose_diagnostic=bool(torch.allclose(a, b, rtol=1e-5, atol=1e-5)),
                any_nan_inf=bool(torch.isnan(b).any() or torch.isinf(b).any()))


def linear_fn(x, W):
    return torch.nn.functional.linear(x, W)


def test_graph_capture(fn, args, torch):
    """Capture one call in a HIP/CUDA graph, replay, and return the replay output."""
    fn(*args)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(*args)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    return out.clone(), g


def main(args):
    import torch
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    options, supported = compile_options()
    control = load_control()
    joined = control._joined_weights[0]
    bias = control._joined_biases[0]
    qkv_shape = list(control.blocks[0].attn.qkv_proj.weight.shape)
    fc_in_shape = list(control.blocks[0].mlp.fc_in.weight.shape)
    width = 1536
    result = dict(
        entry='cross_module_gemm.solution.Solution / cross_module_gemm.core.project',
        call_path='F.linear(x[...,1536], W[10752,1536]) then slice/bias-add',
        joined_weight_shape=list(joined.shape), joined_weight_stride=list(joined.stride()),
        joined_weight_dtype=str(joined.dtype), qkv_weight_shape=qkv_shape,
        fc_in_weight_shape=fc_in_shape, bias_shape=list(bias.shape),
        precision=precision_state(torch),
        inductor_config=inductor_state(),
        compile_options=options, supported_inductor_config=supported,
        environment=dict(torch=torch.__version__, hip=torch.version.hip,
                         device=torch.cuda.get_device_name()),
        note='layer0 real eager decode input; grouped joined weights from control',
        status='ENVIRONMENT_BLOCKED', full_tokens='NOT_RUN', generation_screen='NOT_RUN',
    )

    for m in (1, 4, 8):
        control.generate(['ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR'] * m, 2)
        x = control.captured_input
        call_args = (x, joined)

        # Compile + autotune entirely before any timing; record a clean failure.
        # W is passed as an argument (matches per-layer integration; proven pattern
        # on this DAS build by feat/compiled-decode-tail's fullgraph probe).
        compile_error = None
        try:
            compiled = torch.compile(linear_fn, fullgraph=True, dynamic=False, options=options)
            t0 = time.perf_counter()
            out_compiled = compiled(*call_args).clone()
            torch.cuda.synchronize()
            compile_seconds = time.perf_counter() - t0
        except Exception as exc:
            compile_error = repr(exc)
            compiled = None
            compile_seconds = None
            out_compiled = None

        if compile_error is not None:
            result['M'+str(m)] = dict(M=m, compile_error=compile_error,
                                      status='ENVIRONMENT_BLOCKED_OR_COMPILE_FAIL')
            print(json.dumps({'M': m, 'compile_error': compile_error}, indent=2), flush=True)
            continue

        out_baseline = linear_fn(*call_args).clone()
        torch.cuda.synchronize()

        # A/B interleaved timing.
        rounds = 3
        a_samples, b_samples = [], []
        for _ in range(rounds):
            a_samples += measure(linear_fn, call_args, torch, warmup=10, repeat=50)
            b_samples += measure(compiled, call_args, torch, warmup=10, repeat=50)

        def stat(samples):
            return dict(mean_ms=S.mean(samples), median_ms=S.median(samples),
                        min_ms=min(samples), max_ms=max(samples), n=len(samples))

        # Capture both paths with identical semantics; replay timing excludes dispatch.
        graph_status = 'OK'
        graph_err = None
        try:
            base_out, ga = test_graph_capture(linear_fn, call_args, torch)
            g_out, gb = test_graph_capture(compiled, call_args, torch)
            graph_a, graph_b = [], []
            for r in range(6):
                order = ((ga, graph_a), (gb, graph_b))
                for graph, samples in (order if r % 2 == 0 else order[::-1]):
                    samples.extend(measure(graph.replay, (), torch, 10, 50))
        except Exception as exc:
            graph_status = 'FAILED'
            graph_err = repr(exc)
            g_out = None

        base_names = kernel_names(linear_fn, call_args, torch)
        ind_names = kernel_names(compiled, call_args, torch)
        # Inductor falls back to ATen/rocBLAS when it reuses the same Cijk family
        # and emits no Triton-generated kernel.
        ind_generated = any('triton' in n.lower() for n in ind_names)
        fell_back_to_aten = None if not ind_names else any(
            any(t in n.lower() for t in ('cijk', 'rocblas', 'hipblas', 'tensile'))
            for n in ind_names)

        row = dict(
            M=m, compile_seconds=compile_seconds,
            baseline_kernels=base_names,
            inductor_kernels=ind_names,
            inductor_generated_kernel=ind_generated,
            fell_back_to_aten=fell_back_to_aten,
            baseline_ms=stat(a_samples), inductor_ms=stat(b_samples),
            eager_raw_ms=dict(A=a_samples, B=b_samples),
            graph_baseline_ms=stat(graph_a) if graph_status == 'OK' else None,
            graph_inductor_ms=stat(graph_b) if graph_status == 'OK' else None,
            graph_raw_ms=dict(A=graph_a, B=graph_b) if graph_status == 'OK' else None,
            graph_saved_us=1000*(S.median(graph_a)-S.median(graph_b)) if graph_status == 'OK' else None,
            graph_reduction_percent=100*(1-S.median(graph_b)/S.median(graph_a)) if graph_status == 'OK' else None,
            speedup_median_percent=100*(1-S.median(b_samples)/S.median(a_samples)),
            numerical=compare(out_baseline, out_compiled, torch),
            input_stride=list(x.stride()), input_shape=list(x.shape),
            graph_capture=graph_status, graph_capture_error=graph_err,
            graph_replay_matches=(graph_status == 'OK' and bool(torch.equal(g_out.detach(), out_compiled.detach()))) if g_out is not None else None,
        )
        result['M'+str(m)] = row
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/'result.json').write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps({k: row[k] for k in ('M', 'compile_seconds', 'baseline_ms',
                          'inductor_ms', 'speedup_median_percent', 'graph_capture',
                          'graph_replay_matches')}, indent=2), flush=True)

    rows = [result.get('M'+str(m), {}) for m in (1,4,8)]
    if all(r.get('graph_capture') == 'OK' for r in rows):
        result['status'] = 'NUMERICAL_FAILURE' if any(r['numerical']['any_nan_inf'] or not r['numerical']['allclose_diagnostic'] or not r['graph_replay_matches'] for r in rows) else ('POSITIVE_CANDIDATE' if any(r['graph_saved_us'] > 0 for r in rows) else 'NO_GAIN')
    result['status_scope'] = 'local screen only; full token and generation gates pending'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/'result.json').write_text(json.dumps(result, indent=2, default=str))
    print('RESULT='+str(out/'result.json'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                   ('joined-gemm-inductor-'+time.strftime('%Y%m%dT%H%M%S')))
    args = p.parse_args()
    with torch.inference_mode():
        main(args)
