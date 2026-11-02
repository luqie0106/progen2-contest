#!/usr/bin/env python3
"""Task #4 GPU-resident control path — minimal DCU verification (no candidate code).

Checks on the current integration control path:
  1. Token consistency vs public reference (load1/load2/load4 + load3 coverage)
  2. HIP Graph capture/replay diagnostics (graph_present, replay_calls, counter, position)
  3. Complete generate() wall time (median of measured runs)

A successful Graph capture is itself proof that the captured _step() contains no
.item()/.cpu()/.tolist() (any GPU->CPU sync would abort capture). Non-invasive;
does not modify any solution source.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", default="cross_module_gemm")
    ap.add_argument("--loads", default="load1_b1_l32_g256,load2_b8_l32_g256,load4_b4_l512_g64,load3_b4_l32_g512")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("requires a DCU PyTorch HIP environment")

    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    cases = json.loads((ROOT / "public_test_data" / "public_cases.json").read_text(encoding="utf-8"))["loads"]
    selected = set(args.loads.split(","))
    unknown = selected - {str(c["id"]) for c in cases}
    if unknown:
        raise SystemExit(f"unknown load ids: {sorted(unknown)}")

    submission = Path(args.submission).expanduser().resolve()
    solution = contest.load_solution(submission, assets / "checkpoints" / "progen2-medium",
                                     tokenizer_path, device)

    result = {
        "purpose": "gpu_resident_control_path_verification",
        "submission": str(submission),
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "hip": torch.version.hip,
        "warmup": args.warmup, "repeat": args.repeat,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "loads": [],
    }

    for load in cases:
        lid = str(load["id"])
        if lid not in selected:
            continue
        batch = int(load["batch_size"]); length = int(load["prefix_tokens"]); tokens = int(load["new_tokens"])
        prefixes = load["prefixes"]; warmup_prefixes = load["warmup_prefixes"]
        reference = load["reference_outputs"]

        for _ in range(args.warmup):
            solution.reset()
            solution.generate(warmup_prefixes, tokens)
        torch.cuda.synchronize()

        solution.reset()
        out = solution.generate(prefixes, tokens)
        torch.cuda.synchronize()
        diag = solution.diagnostics()
        state_ok = (diag["counter"] == tokens and diag["position"] == length + tokens - 1
                    and diag["replay_calls"] == tokens - 1 and diag["graph_present"])

        times = []
        for _ in range(args.repeat):
            solution.reset()
            contest.synchronize(device, torch)
            t0 = time.perf_counter()
            solution.generate(prefixes, tokens)
            contest.synchronize(device, torch)
            times.append((time.perf_counter() - t0) * 1000.0)

        row = {
            "load_id": lid, "batch": batch, "prefix": length, "new": tokens,
            "token_match": out == reference,
            "graph_present": diag["graph_present"], "mode": diag["mode"],
            "replay_calls": diag["replay_calls"], "counter": diag["counter"],
            "position": diag["position"],
            "state_ok": state_ok,
            "generate_wall_ms": {
                "min": round(min(times), 3),
                "median": round(statistics.median(times), 3),
                "max": round(max(times), 3),
            },
        }
        result["loads"].append(row)
        print(f"[{lid}] match={row['token_match']} graph={row['graph_present']} "
              f"replay={row['replay_calls']} counter={row['counter']} pos={row['position']} "
              f"state_ok={row['state_ok']} wall_ms={row['generate_wall_ms']['median']}", flush=True)

    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
