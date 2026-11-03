#!/usr/bin/env python3
"""Phase-1: joined-projection GEMM quick screen — current F.linear vs Inductor max-autotune.

Loads the real ProGen2-medium weights, builds the joined [10752,1536] weight
(concat of grouped QKV [4608,1536] and MLP fc_in [6144,1536]), and benchmarks
the exact `F.linear(x, W)` decode call for M=1/4/8 against
`torch.compile(..., mode="max-autotune")`.

Reports, per M: device latency (CUDA events, A/B interleaved), the actually
selected kernel names (from a CUDA profiler), numerical error, input/output
layout, HIP Graph capture/replay status, and whether compilation/autotune
completed before timing. No full-model generation, no new Profiler campaign.
"""
import argparse
import json
import math
import statistics as S
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'progen2'))


def load_joined_weight(torch):
    from models.progen.modeling_progen import ProGenForCausalLM
    model = ProGenForCausalLM.from_pretrained(
        str(ROOT/'progen2/checkpoints/progen2-medium'),
        torch_dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True)
    model.eval().to('cuda:0')
    layer0 = model.transformer.h[0]
    qkv_w = layer0.attn.qkv_proj.weight.detach()
    fc_in_w = layer0.mlp.fc_in.weight.detach()
    joined = torch.cat((qkv_w, fc_in_w), dim=0).contiguous()
    bias = layer0.mlp.fc_in.bias.detach()
    return joined, bias, list(qkv_w.shape), list(fc_in_w.shape)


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
    a = a.detach().float().contiguous()
    b = b.detach().float().contiguous()
    diff = (a - b).abs()
    rel = diff / a.abs().clamp_min(1e-30)
    return dict(shape=list(a.shape), dtype=str(a.dtype), stride=list(a.stride()),
                max_abs_error=float(diff.max()),
                max_rel_error=float(rel.max()),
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
    # Inductor has its own TF32 toggle that defaults to True; keep FP32 exact.
    inductor_allow_tf32_default = None
    try:
        import torch._inductor.config as cfg
        inductor_allow_tf32_default = cfg.allow_tf32
        cfg.allow_tf32 = False
        # max-autotune on this DAS build reuses a cudagraph output buffer; disable
        # it so each call returns a fresh tensor and the outer graph capture stays clean.
        cfg.triton.cudagraphs = False
    except Exception:
        pass

    joined, bias, qkv_shape, fc_in_shape = load_joined_weight(torch)
    width = 1536
    result = dict(
        entry='cross_module_gemm.solution.Solution / cross_module_gemm.core.project',
        call_path='F.linear(x[...,1536], W[10752,1536]) then slice/bias-add',
        joined_weight_shape=list(joined.shape), joined_weight_stride=list(joined.stride()),
        joined_weight_dtype=str(joined.dtype), qkv_weight_shape=qkv_shape,
        fc_in_weight_shape=fc_in_shape, bias_shape=list(bias.shape),
        precision=precision_state(torch),
        inductor_config=inductor_state(),
        inductor_allow_tf32_default=inductor_allow_tf32_default,
        inductor_allow_tf32_set=False,
        note='input x is random FP32 [M,1,1536]; weights/bias are real model tensors',
    )

    for m in (1, 4, 8):
        x = torch.randn((m, 1, width), dtype=torch.float32, device='cuda:0')
        call_args = (x, joined)

        # Compile + autotune entirely before any timing; record a clean failure.
        # W is passed as an argument (matches per-layer integration; proven pattern
        # on this DAS build by feat/compiled-decode-tail's fullgraph probe).
        compile_error = None
        try:
            compiled = torch.compile(linear_fn, mode='max-autotune')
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

        # Graph capture on the compiled path only (baseline is trivially capturable).
        graph_status = 'OK'
        graph_err = None
        try:
            g_out, _ = test_graph_capture(compiled, call_args, torch)
        except Exception as exc:
            graph_status = 'FAILED'
            graph_err = repr(exc)
            g_out = None

        base_names = kernel_names(linear_fn, call_args, torch)
        ind_names = kernel_names(compiled, call_args, torch)
        # Inductor falls back to ATen/rocBLAS when it reuses the same Cijk family
        # and emits no Triton-generated kernel.
        ind_generated = any('triton' in n.lower() for n in ind_names)
        fell_back_to_aten = (not ind_generated) or bool(set(base_names) & set(ind_names))

        row = dict(
            M=m, compile_seconds=compile_seconds,
            baseline_kernels=base_names,
            inductor_kernels=ind_names,
            inductor_generated_kernel=ind_generated,
            fell_back_to_aten=fell_back_to_aten,
            baseline_ms=stat(a_samples), inductor_ms=stat(b_samples),
            speedup_median_percent=100*(1-S.median(b_samples)/S.median(a_samples)),
            numerical=compare(out_baseline, out_compiled, torch),
            input_stride=list(x.stride()), input_shape=list(x.shape),
            graph_capture=graph_status, graph_capture_error=graph_err,
            graph_replay_matches=(graph_status == 'OK' and bool(torch.equal(g_out.detach(), out_compiled.detach()))) if g_out is not None else None,
        )
        result['M'+str(m)] = row
        print(json.dumps({k: row[k] for k in ('M', 'compile_seconds', 'baseline_ms',
                          'inductor_ms', 'speedup_median_percent', 'graph_capture',
                          'graph_replay_matches')}, indent=2), flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/'result.json').write_text(json.dumps(result, indent=2))
    print('RESULT='+str(out/'result.json'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                   ('joined-gemm-inductor-'+time.strftime('%Y%m%dT%H%M%S')))
    args = p.parse_args()
    main(args)
