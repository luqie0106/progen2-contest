#!/usr/bin/env python3
"""B1 vs B8 short-window device-time comparison for Load2 batch-efficiency.

Targets the current integration (submission -> attention_cap288). For load1 (B1)
and load2 (B8) it runs one short generation under torch.profiler (CUDA activities)
and prints per-kernel device time (per call and total), plus per-token device time.
This is a diagnostic comparison, not a contest benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def aggregate_device_events(prof):
    """Group raw device activities (kernels/copies) by name -> calls, total us."""
    groups = {}
    for event in prof.events():
        kind = str(getattr(event, "device_type", "")).split(".")[-1].upper()
        if kind not in {"CUDA", "HIP"}:
            continue
        key = event.key
        row = groups.setdefault(key, {"name": key, "calls": 0, "total_us": 0.0})
        row["calls"] += 1
        row["total_us"] += event.time_range.elapsed_us()
    return sorted(groups.values(), key=lambda r: r["total_us"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="submission")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tokens", type=int, default=16,
                        help="Short generation window (includes prefill + decode)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer
    from torch.profiler import ProfilerActivity, profile

    device = torch.device(args.device)
    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    loads = {str(l["id"]): l for l in json.loads(
        (ROOT / "public_test_data/public_cases.json").read_text(encoding="utf-8"))["loads"]}
    solution = contest.load_solution(Path(args.submission).resolve(),
                                     assets / "checkpoints" / "progen2-medium",
                                     tokenizer_path, args.device)
    contest.synchronize(device, torch)

    results = {}
    for load_id in ("load1_b1_l32_g256", "load2_b8_l32_g256"):
        load = loads[load_id]
        batch = int(load["batch_size"])
        # Warmup: trigger full-step graph capture + any compile before profiling.
        if hasattr(solution, "reset"):
            solution.reset()
        solution.generate(load["warmup_prefixes"], args.tokens)
        contest.synchronize(device, torch)
        if hasattr(solution, "reset"):
            solution.reset()
        contest.synchronize(device, torch)
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof.start()
        solution.generate(load["prefixes"], args.tokens)
        contest.synchronize(device, torch)
        prof.stop()
        events = aggregate_device_events(prof)
        total_device_us = sum(r["total_us"] for r in events)
        results[load_id] = {"batch": batch, "tokens": args.tokens,
                            "events": events, "total_device_us": total_device_us}
        print(f"\n=== {load_id} (B={batch}, window={args.tokens} tokens) "
              f"total_device={total_device_us:.0f}us ===", flush=True)
        for r in events[:args.top]:
            print(f"  {r['name']:60s} calls={r['calls']:5d} total={r['total_us']:9.0f}us "
                  f"per_call={r['total_us']/r['calls']:7.1f}us", flush=True)

    b1 = results["load1_b1_l32_g256"]
    b8 = results["load2_b8_l32_g256"]
    print("\n=== per-token device time (total_device_us / tokens) ===", flush=True)
    print(f"  B1: {b1['total_device_us']/args.tokens:.1f} us/token", flush=True)
    print(f"  B8: {b8['total_device_us']/args.tokens:.1f} us/token", flush=True)
    print(f"  B8/B1: {b8['total_device_us']/b1['total_device_us']:.3f}x", flush=True)

    # Side-by-side for kernels present in both (matched by exact name).
    b1m = {r["name"]: r for r in b1["events"]}
    b8m = {r["name"]: r for r in b8["events"]}
    shared = sorted(set(b1m) & set(b8m),
                    key=lambda n: b8m[n]["total_us"] + b1m[n]["total_us"], reverse=True)
    print("\n=== shared kernels: B1 vs B8 per-call device us ===", flush=True)
    for name in shared:
        print(f"  {name:56s} B1={b1m[name]['total_us']/b1m[name]['calls']:8.1f}us x{b1m[name]['calls']:4d} | "
              f"B8={b8m[name]['total_us']/b8m[name]['calls']:8.1f}us x{b8m[name]['calls']:4d}", flush=True)
    # Kernels only present on one side (e.g. batch-specific compiled variants).
    only_b1 = set(b1m) - set(b8m)
    only_b8 = set(b8m) - set(b1m)
    if only_b1:
        print("\n=== only in B1 ===", flush=True)
        for n in sorted(only_b1, key=lambda n: -b1m[n]["total_us"])[:10]:
            print(f"  {n}  {b1m[n]['total_us']:.0f}us x{b1m[n]['calls']}", flush=True)
    if only_b8:
        print("\n=== only in B8 ===", flush=True)
        for n in sorted(only_b8, key=lambda n: -b8m[n]["total_us"])[:10]:
            print(f"  {n}  {b8m[n]['total_us']:.0f}us x{b8m[n]['calls']}", flush=True)


if __name__ == "__main__":
    main()
