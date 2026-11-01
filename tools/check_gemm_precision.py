#!/usr/bin/env python3
"""Probe whether FP16/BF16 GEMMs actually beat FP32 on this DCU.

Quantization work is only worth building if the low-precision matrix multiply is
faster at the shapes ProGen2-medium really uses. This measures every Linear
projection of the model at decode sizes (N = 1..8, one token per sequence) and
prefill sizes (N = batch * seq), for FP32 / FP16 / BF16, with the weight already
resident in the target dtype -- the same layout a real quantized module would use.

Two questions it answers before any model-level work:

  1. Does low precision beat FP32 for the shapes that matter?
  2. For N = 1..8 decode, is the win compute-bound (tensor cores) or only
     weight-traffic-bound (half the bytes read)? The reported weight bandwidth
     separates those cases.

Read-only: loads no model, no tokenizer, touches no repository file.

Target environment: Python 3.10 + Torch 2.4.1 from the DCU image (DTK 25.04).

Usage:
    python tools/check_gemm_precision.py --device cuda:0
    python tools/check_gemm_precision.py --device cuda:0 --json /root/gemm.json
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

# ProGen2-medium: hidden 1536, intermediate 6144, vocab 32, 27 layers.
PROJECTIONS = (
    ("qkv_proj", 1536, 4608),
    ("out_proj", 1536, 1536),
    ("fc_in", 1536, 6144),
    ("fc_out", 6144, 1536),
    ("lm_head", 1536, 32),
)

# N = tokens presented to one Linear call. 1/4/8 are single-token decode at the
# four competition batch sizes; 32/128/256/2048 are the corresponding prefills.
N_VALUES = (1, 4, 8, 32, 128, 256, 2048)

DTYPES = (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16))


def iterations_for(n):
    if n <= 8:
        return 60
    if n <= 256:
        return 25
    return 8


def bench(call, warmup, iters, device):
    with torch.inference_mode():
        for _ in range(warmup):
            call()
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            call()
        end.record()
        torch.cuda.synchronize(device)
    return start.elapsed_time(end) / iters


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--ns", default=None,
                        help="comma-separated N subset (default: all)")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print(f"FAILED: no DCU/HIP device visible ({args.device})", file=sys.stderr)
        return 2
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)

    print("===== environment =====", flush=True)
    print(f"torch       {torch.__version__}")
    print(f"hip         {torch.version.hip}")
    print(f"device      {torch.cuda.get_device_name(device)}")
    print(f"gcnArchName {getattr(props, 'gcnArchName', 'n/a')}")
    print(f"memory      {props.total_memory / 1024 ** 3:.1f} GiB")
    try:
        print(f"fp16_reduced_precision_reduction "
              f"{torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}")
        print(f"bf16_reduced_precision_reduction "
              f"{torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}")
    except Exception as exc:
        print(f"reduction flags unavailable: {exc}")

    ns = N_VALUES
    if args.ns:
        wanted = tuple(int(x) for x in args.ns.split(",") if x.strip())
        unknown = set(wanted) - set(N_VALUES)
        if unknown:
            print(f"FAILED: unknown N values {sorted(unknown)}; allowed {list(N_VALUES)}",
                  file=sys.stderr)
            return 2
        ns = wanted

    generator = torch.Generator(device="cpu").manual_seed(23)
    records = []

    for name, k, m in PROJECTIONS:
        print(f"\n===== {name}: (N,{k}) @ ({k},{m}) =====", flush=True)
        print(f"{'N':>6} " + " ".join(f"{d:>12}" for d, _ in DTYPES) + "   fp16/fp32  bf16/fp32",
              flush=True)
        weight_fp32 = torch.randn(m, k, generator=generator, dtype=torch.float32) / (k ** 0.5)
        weight_fp32 = weight_fp32.to(device)
        for n in ns:
            x_fp32 = torch.randn(n, k, generator=generator, dtype=torch.float32).to(device)
            row = {"projection": name, "n": n, "ms": {}, "gflops": {}, "weight_gbps": {},
                   "max_abs_diff": {}}
            reference = None
            cells = []
            for dtype_name, dtype in DTYPES:
                weight = weight_fp32.to(dtype)
                x = x_fp32.to(dtype)
                iters = iterations_for(n)
                ms = bench(lambda: F.linear(x, weight), max(3, iters // 10), iters, device)
                flops = 2.0 * n * k * m
                gflops = flops / (ms * 1e-3) / 1e9
                bytes_read = m * k * x.element_size()
                gbps = bytes_read / (ms * 1e-3) / 1e9
                row["ms"][dtype_name] = round(ms, 6)
                row["gflops"][dtype_name] = round(gflops, 2)
                row["weight_gbps"][dtype_name] = round(gbps, 2)
                if dtype_name == "fp32":
                    reference = F.linear(x, weight).float()
                else:
                    got = F.linear(x, weight).float()
                    row["max_abs_diff"][dtype_name] = float((got - reference).abs().max())
                cells.append(f"{ms:12.4f}")
            row["speedup"] = {d: round(row["ms"]["fp32"] / row["ms"][d], 3)
                              for d, _ in DTYPES if d != "fp32"}
            print(f"{n:>6} " + " ".join(f"{c:>12}" for c in cells)
                  + f"   {row['speedup']['fp16']:>8.2f}x {row['speedup']['bf16']:>8.2f}x",
                  flush=True)
            if n <= 8:
                print(f"{'':>6} weight GB/s: "
                      + "  ".join(f"{d}={row['weight_gbps'][d]:.1f}" for d, _ in DTYPES)
                      + f"   max|d| fp16={row['max_abs_diff'].get('fp16', 0):.3e}"
                      + f" bf16={row['max_abs_diff'].get('bf16', 0):.3e}",
                      flush=True)
            records.append(row)

    print("\n===== verdict: speedup over FP32 =====", flush=True)
    verdict = {}
    for name, _k, _m in PROJECTIONS:
        for n in (1, 8, 2048):
            rows = [r for r in records if r["projection"] == name and r["n"] == n]
            if not rows:
                continue
            row = rows[0]
            verdict[f"{name}@N{n}"] = row["speedup"]
            print(f"{name:<10} N={n:<5} fp16 {row['speedup']['fp16']:.2f}x   "
                  f"bf16 {row['speedup']['bf16']:.2f}x", flush=True)

    print("\nInterpretation: at N=1..8 a GEMM reads every weight once, so a speedup "
          "close to 2x with weight GB/s near the memory ceiling means the win is "
          "bandwidth, not tensor cores. A speedup near 1.0x means low-precision "
          "Linear has no upside on this device at decode shapes.", flush=True)

    if args.json:
        payload = {"environment": {"torch": torch.__version__, "hip": torch.version.hip,
                                   "device": torch.cuda.get_device_name(device),
                                   "gcnArchName": getattr(props, "gcnArchName", None)},
                   "projections": [{"name": n, "k": k, "m": m} for n, k, m in PROJECTIONS],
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
        import traceback
        traceback.print_exc()
        sys.exit(1)
