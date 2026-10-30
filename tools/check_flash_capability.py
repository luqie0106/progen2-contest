#!/usr/bin/env python3
"""Standalone SDPA/Flash capability probe for the DCU. No repo code, no weights.

For every (dtype, shape, backend) it forces exactly one SDPA backend and reports
whether PyTorch could dispatch that call at all. ``sdpa_kernel`` with a single
backend raises instead of silently falling back, so a success under
FLASH_ATTENTION means the fused kernel accepted the input. ``--profile`` also
dumps the device kernel names that actually executed, which is the only direct
evidence that a fused Attention kernel ran rather than a math decomposition.

Read-only: touches no repository file, loads no model, needs no tokenizer.

Target environment: Python 3.10 + Torch 2.4.1 from the DCU image (DTK 25.04).

Usage:
    python tools/check_flash_capability.py --device cuda:0
    python tools/check_flash_capability.py --device cuda:0 --profile
    python tools/check_flash_capability.py --device cuda:0 --json flash-probe.json
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# ProGen2-medium geometry: 16 heads, head dimension 96, rotary dimension 48.
HEADS = 16
HEAD_DIM = 96
SCALE = 1.0 / float(torch.sqrt(torch.tensor(float(HEAD_DIM))))

# (name, q_len, kv_len, is_causal, uses_bool_mask)
SHAPES = (
    ("prefill_32x32", 32, 32, True, False),
    ("prefill_512x512", 512, 512, True, False),
    ("decode_1x32", 1, 32, False, False),
    ("decode_1x256", 1, 256, False, False),
    ("cached_chunk_8x256", 8, 256, False, True),
)

DTYPES = (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16))

BACKENDS = [
    ("FLASH", getattr(SDPBackend, "FLASH_ATTENTION", None)),
    ("EFFICIENT", getattr(SDPBackend, "EFFICIENT_ATTENTION", None)),
    ("MATH", getattr(SDPBackend, "MATH", None)),
    ("CUDNN", getattr(SDPBackend, "CUDNN_ATTENTION", None)),
]


def build_inputs(device, dtype, q_len, kv_len, uses_bool_mask, seed=23):
    generator = torch.Generator(device=str(device)).manual_seed(seed)
    shape_q = (1, HEADS, q_len, HEAD_DIM)
    shape_kv = (1, HEADS, kv_len, HEAD_DIM)
    make = lambda shape: torch.randn(shape, generator=generator, device=device,
                                     dtype=torch.float32).to(dtype)
    mask = None
    if uses_bool_mask:
        causal = torch.tril(torch.ones(kv_len, kv_len, dtype=torch.bool, device=device))
        mask = causal[kv_len - q_len:kv_len, :kv_len].view(1, 1, q_len, kv_len)
    return make(shape_q), make(shape_kv), make(shape_kv), mask


def call_sdpa(q, k, v, mask, is_causal):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=is_causal, scale=SCALE)


def device_kernels(device, q, k, v, mask, is_causal, repeats=3):
    """Return (name, microseconds per call) for kernels with nonzero device work."""
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with torch.inference_mode():
        for _ in range(2):
            call_sdpa(q, k, v, mask, is_causal)
        torch.cuda.synchronize(device)
        with profile(activities=activities) as prof:
            for _ in range(repeats):
                call_sdpa(q, k, v, mask, is_causal)
            torch.cuda.synchronize(device)
    names = []
    for event in prof.key_averages():
        # Torch reports self_device_time_total in microseconds, totalled over repeats.
        device_time = getattr(event, "self_device_time_total", 0)
        if device_time and device_time > 0:
            names.append((event.key, float(device_time) / repeats))
    names.sort(key=lambda item: item[1], reverse=True)
    return names


def time_sdpa(device, q, k, v, mask, is_causal, warmup=5, iters=20):
    with torch.inference_mode():
        for _ in range(warmup):
            call_sdpa(q, k, v, mask, is_causal)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            call_sdpa(q, k, v, mask, is_causal)
        end.record()
        torch.cuda.synchronize(device)
    return start.elapsed_time(end) / iters


def reference_fp32_math(device, q_len, kv_len, uses_bool_mask):
    """Math-backend FP32 result, computed once per shape as the error reference."""
    q, k, v, mask = build_inputs(device, torch.float32, q_len, kv_len, uses_bool_mask)
    is_causal = kv_len == q_len and q_len > 1
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        return call_sdpa(q, k, v, mask, is_causal).double()


def probe_one(device, backend, dtype_name, dtype, shape_spec, want_profile):
    name, q_len, kv_len, is_causal, uses_bool_mask = shape_spec
    record = {"dtype": dtype_name, "shape": name, "backend": backend,
              "status": "unknown", "error": None, "kernel_names": [], "ms": None,
              "max_abs_diff_vs_fp32_math": None}
    try:
        q, k, v, mask = build_inputs(device, dtype, q_len, kv_len, uses_bool_mask)
        with torch.inference_mode(), sdpa_kernel(backend):
            out = call_sdpa(q, k, v, mask, is_causal)
        torch.cuda.synchronize(device)
        if not torch.isfinite(out).all():
            record.update(status="non_finite")
            return record, None
        record["status"] = "ok"
        reference = reference_fp32_math(device, q_len, kv_len, uses_bool_mask)
        record["max_abs_diff_vs_fp32_math"] = float(
            (out.double() - reference).abs().max())
        record["ms"] = round(time_sdpa(device, q, k, v, mask, is_causal), 4)
        if want_profile:
            record["kernel_names"] = device_kernels(device, q, k, v, mask, is_causal)
        return record, out
    except Exception as exc:  # capability result, never a silent fallback
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0]}"
        return record, None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", action="store_true",
                        help="capture real device kernel names for successful calls")
    parser.add_argument("--json", type=Path, default=None,
                        help="write the full machine-readable result here")
    parser.add_argument("--shapes", default=None,
                        help="comma-separated subset of shape names (default: all)")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print(f"FAILED: no DCU/HIP device visible through torch.cuda ({args.device})",
              file=sys.stderr)
        return 2
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)

    print("===== environment =====", flush=True)
    print(f"torch            {torch.__version__}")
    print(f"torch.version.hip {torch.version.hip}")
    print(f"device           {torch.cuda.get_device_name(device)}")
    print(f"gcnArchName      {getattr(props, 'gcnArchName', 'n/a')}")
    print(f"total_memory     {props.total_memory / 1024 ** 3:.1f} GiB")
    try:
        print(f"SDK flags        flash={torch.backends.cuda.flash_sdp_enabled()} "
              f"efficient={torch.backends.cuda.mem_efficient_sdp_enabled()} "
              f"math={torch.backends.cuda.math_sdp_enabled()}")
        print(f"allow_fp16_reduced_precision_reduction "
              f"{torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}")
        print(f"allow_bf16_reduced_precision_reduction "
              f"{torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}")
    except Exception as exc:
        print(f"some backend flags unavailable: {exc}")

    shapes = SHAPES
    if args.shapes:
        wanted = {item.strip() for item in args.shapes.split(",") if item.strip()}
        shapes = tuple(spec for spec in SHAPES if spec[0] in wanted)
        unknown = wanted - {spec[0] for spec in SHAPES}
        if unknown:
            print(f"FAILED: unknown shapes {sorted(unknown)}", file=sys.stderr)
            return 2

    records = []
    for backend_name, backend in BACKENDS:
        if backend is None:
            continue
        print(f"\n===== forcing {backend_name} only =====", flush=True)
        for dtype_name, dtype in DTYPES:
            for shape_spec in shapes:
                record, _ = probe_one(device, backend, dtype_name, dtype,
                                      shape_spec, args.profile)
                records.append(record)
                detail = record["error"] or (
                    f"{record['ms']} ms, max|d|={record['max_abs_diff_vs_fp32_math']:.3e}")
                print(f"  {dtype_name:<4} {record['shape']:<19} "
                      f"{record['status']:<9} {detail}", flush=True)
                if args.profile and record["kernel_names"]:
                    for kernel, microseconds in record["kernel_names"][:4]:
                        print(f"        kernel {kernel}  ({microseconds:.3f} us/call)", flush=True)

    print("\n===== verdict =====", flush=True)
    verdict = {}
    for dtype_name, _ in DTYPES:
        for backend_name, _ in BACKENDS:
            rows = [r for r in records
                    if r["dtype"] == dtype_name and r["backend"] == backend_name]
            if not rows:
                continue
            ok = [r["shape"] for r in rows if r["status"] == "ok"]
            if ok:
                verdict[f"{backend_name}/{dtype_name}"] = {"supported": True, "shapes": ok}
                print(f"{backend_name:<10} {dtype_name:<4} SUPPORTED on {', '.join(ok)}")
            else:
                first = next(r for r in rows if r["status"] != "ok")
                verdict[f"{backend_name}/{dtype_name}"] = {
                    "supported": False, "reason": first["error"],
                    "status": first["status"], "shape": first["shape"]}
                print(f"{backend_name:<10} {dtype_name:<4} NOT SUPPORTED "
                      f"({first['shape']}): {first['error']}")

    print("\nReminder: a FLASH success here only proves dispatch. Confirm the fused "
          "kernel in the profile before calling it a Flash result; a failure is a "
          "capability finding, not a performance number.", flush=True)

    if args.json:
        payload = {"environment": {
            "torch": torch.__version__, "hip": torch.version.hip,
            "device": torch.cuda.get_device_name(device),
            "gcnArchName": getattr(props, "gcnArchName", None),
            "total_memory_gib": round(props.total_memory / 1024 ** 3, 2)},
            "head_dim": HEAD_DIM, "heads": HEADS, "scale": SCALE,
            "records": records, "verdict": verdict}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved: {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
