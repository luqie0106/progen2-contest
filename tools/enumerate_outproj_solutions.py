#!/usr/bin/env python3
"""Enumerate + device-time rocBLAS solutions for attention out_proj [1536,1536].

Motivation: B8 decode shows out_proj ~+60% per-call vs B1 (28.3us vs 17.7us) because
the model's default Linear uses a WGM1 (M=1) solution for M=8, while native fc_out
correctly routes M=8 to a WGM8 solution (frozen index 9465). This script finds the
fastest out_proj solution index per M so it can be frozen into a routes map.

Device timing is via CUDA events around repeated plan.run(), not host enqueue time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="submission")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--m", type=int, nargs="+", default=[8, 1, 4])
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()

    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer
    from mlp_native.runtime import load_native

    device = torch.device(args.device)
    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    solution = contest.load_solution(Path(args.submission).resolve(),
                                     assets / "checkpoints" / "progen2-medium",
                                     tokenizer_path, args.device)
    contest.synchronize(device, torch)
    native = load_native()

    block0 = list(solution.model.transformer.h)[0]
    out_proj = block0.attn.out_proj
    w = out_proj.weight
    # out_proj has bias=False; a zero bias keeps LinearPlan's beta=1 path
    # bit-equivalent to the plain mm(x, W^T) used by the original Linear.
    b = out_proj.bias if out_proj.bias is not None else torch.zeros(
        w.shape[0], dtype=w.dtype, device=w.device)
    assert w.shape == (1536, 1536) and b.shape == (1536,), w.shape
    plan = native.LinearPlan(w, b, {1: -1, 4: -1, 8: -1})

    def bench(x, index, warmup, repeat):
        for _ in range(warmup):
            plan.run(x, index)
        torch.cuda.synchronize(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            plan.run(x, index)
        end.record()
        torch.cuda.synchronize(device)
        return start.elapsed_time(end) * 1000.0 / repeat  # us per call

    report = {"out_proj_shape": list(w.shape), "cases": []}
    with torch.inference_mode():
        for m in args.m:
            x = torch.randn((m, 1, 1536), dtype=torch.float32, device=device)
            # 8880 is explicitly retired in native.cpp; skip it.
            indices = [i for i in plan.enumerate(x) if int(i) != 8880]
            print(f"\n=== M={m}: {len(indices)} solutions, benchmarking ===", flush=True)
            rows = []
            for idx in indices:
                t = bench(x, idx, args.warmup, args.repeat)
                rows.append({"index": int(idx), "us": t})
            rows.sort(key=lambda r: r["us"])
            report["cases"].append({"M": m, "solutions": len(indices), "top": rows[:args.top]})
            print(f"  top {args.top} for M={m}:", flush=True)
            for r in rows[:args.top]:
                print(f"    idx={r['index']:6d}  {r['us']:8.2f} us/call", flush=True)

    print("\n=== frozen routes suggestion (out_proj) ===", flush=True)
    suggestion = {}
    for case in report["cases"]:
        if case["top"]:
            suggestion[str(case["M"])] = case["top"][0]["index"]
    print(json.dumps(suggestion, indent=2), flush=True)


if __name__ == "__main__":
    main()
