#!/usr/bin/env python3
"""Repeated synchronized competition-workload timings and reference comparisons."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from run_storage import create_run_dir, set_run_permissions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def git_output(*args):
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="baseline", help="Directory containing solution.py")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=nonnegative, default=1, help="Warmup calls per workload (default: 1)")
    parser.add_argument("--repeat", type=positive, default=1, help="Measured calls per workload (default: 1)")
    parser.add_argument("--load", action="append", help="Load ID; repeat to select several (default: all)")
    parser.add_argument("--output-root", default=str(ROOT / "data" / "benchmarks"))
    args = parser.parse_args()
    from quant_suite_results import runtime_environment
    runtime = runtime_environment(args.device)
    expected_runtime = os.environ.get('QUANT_SUITE_RUNTIME_FILE')
    if expected_runtime:
        expected = json.loads(Path(expected_runtime).read_text(encoding='utf-8'))
        observed = copy.deepcopy(runtime)
        # Scope/dtype are supplied only to the benchmark process by the suite.
        for key in ('PROGEN_QUANT_SCOPE', 'PROGEN_QUANT_DTYPE'):
            observed['environment'].pop(key, None)
            expected['environment'].pop(key, None)
        if observed != expected:
            raise RuntimeError('Runtime changed since suite preflight; rerun the suite')
    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("Benchmark requires a DCU PyTorch HIP environment and a cuda device")
    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text(encoding="utf-8"))["loads"]
    selected = set(args.load or [])
    unknown = selected - {str(load["id"]) for load in loads}
    if unknown:
        parser.error(f"Unknown load IDs: {sorted(unknown)}")
    output_root = Path(args.output_root).expanduser().resolve()
    run = create_run_dir(output_root, ROOT)
    print(f"Benchmark output: {run}", flush=True)
    submission = Path(args.submission).expanduser().resolve()
    result = {"purpose": "diagnostic_benchmark_not_contest_record", "submission": str(submission),
              "git_commit": git_output("rev-parse", "HEAD"), "git_status": git_output("status", "--short", "--branch"),
              "git_branch": git_output("branch", "--show-current") or None,
              "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "hip": torch.version.hip,
              "warmup_per_load": args.warmup, "repeat_per_load": args.repeat,
              "runtime_environment": runtime,
              "quant_suite_id": os.environ.get("QUANT_SUITE_ID"),
              "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "loads": []}

    def save():
        (run / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        solution = contest.load_solution(submission, assets / "checkpoints/progen2-medium", tokenizer_path, args.device)
        contest.synchronize(device, torch)
        for load in loads:
            load_id = str(load["id"])
            if selected and load_id not in selected:
                continue
            batch, length, tokens = (int(load[k]) for k in ("batch_size", "prefix_tokens", "new_tokens"))
            for prefixes in (load["warmup_prefixes"], load["prefixes"]):
                contest.validate_prefixes(tokenizer, prefixes, batch, length)
            reference = contest.validate_outputs(load["reference_outputs"], batch, tokens)
            row = {"load_id": load_id, "batch_size": batch, "prefix_tokens": length,
                   "new_tokens": tokens, "runs": []}
            result["loads"].append(row)
            save()
            print(f"\n[{load_id}] warmup={args.warmup}, repeat={args.repeat}", flush=True)
            for _ in range(args.warmup):
                if hasattr(solution, "reset"):
                    solution.reset()
                warmup = solution.generate(load["warmup_prefixes"], tokens)
                contest.synchronize(device, torch)
                contest.validate_outputs(warmup, batch, tokens)
            for index in range(args.repeat):
                if hasattr(solution, "reset"):
                    solution.reset()
                contest.synchronize(device, torch)
                start = time.perf_counter()
                outputs = solution.generate(load["prefixes"], tokens)
                contest.synchronize(device, torch)
                elapsed = time.perf_counter() - start
                outputs = contest.validate_outputs(outputs, batch, tokens)
                same = sum(a == b for actual, expected in zip(outputs, reference) for a, b in zip(actual, expected))
                total = batch * tokens
                row["runs"].append({"iteration": index + 1, "time_s": elapsed, "same": same,
                                    "total": total, "consistency_rate": same / total, "exact_match": same == total})
                save()
                print(f"[{load_id}] run {index + 1}: {elapsed:.6f}s, same={same}/{total}, consistency={100 * same / total:.2f}%", flush=True)
        result["status"] = "completed"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        raise
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        set_run_permissions(run)
        print(f"Saved benchmark: {run}", flush=True)


if __name__ == "__main__":
    main()
