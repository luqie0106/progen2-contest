#!/usr/bin/env python3
"""Run baseline/static-KV benchmarks and separate matched short-window profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

from run_storage import create_run_dir, set_run_permissions

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"baseline": "baseline", "kv_static": "submission/kv_static"}
KV_ROPE_VARIANTS = {**VARIANTS, "rope_cache": "rope_cache", "kv_rope": "kv_rope"}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def commands(args, run, variant_paths=VARIANTS):
    for index in range(0 if args.profile_only else args.rounds):
        variants = list(variant_paths.items())
        if index % 2:
            variants.reverse()
        for label, submission in variants:
            name = f"round{index + 1}-{label}"
            yield f"bench-{name}", [
                sys.executable, "-u", str(ROOT / "tools/benchmark_inference.py"),
                "--submission", submission, "--device", args.device,
                "--warmup", str(args.warmup), "--repeat", str(args.repeat),
                "--output-root", str(run / "bench" / name),
            ], run / "bench" / name, "result.json"
    for label, submission in variant_paths.items():
        command = [
            sys.executable, "-u", str(ROOT / "tools/profile_inference.py"),
            "--submission", submission, "--device", args.device,
            "--load", args.profile_load, "--profile-tokens", str(args.profile_tokens),
            "--activities", "cpu+cuda", "--module-scopes", "--module-report",
            "--module-expand", "transformer.h.0.attn", "--module-top", "12",
            "--output-root", str(run / "profile" / label),
        ]
        if args.trace:
            command.append("--trace")
        yield f"profile-{label}", command, run / "profile" / label, "metadata.json"


def source_state():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                              capture_output=True).stdout
    return {"commit": git("rev-parse", "HEAD").decode().strip(),
            "branch": git("branch", "--show-current").decode().strip(),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest()}


def run_command(command, log_path):
    print(shlex.join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def benchmark_summary(baseline, candidate, variant="kv_static"):
    if baseline["status"] != "completed" or candidate["status"] != "completed":
        raise ValueError("Both benchmarks must be completed")
    references = {load["load_id"]: load for load in baseline["loads"]}
    if set(references) != {load["load_id"] for load in candidate["loads"]}:
        raise ValueError("Benchmark load IDs differ")
    rows = []
    for load in candidate["loads"]:
        reference = references[load["load_id"]]
        baseline_s = statistics.median(row["time_s"] for row in reference["runs"])
        candidate_s = statistics.median(row["time_s"] for row in load["runs"])
        exact = all(row["same"] == row["total"] for group in (reference, load) for row in group["runs"])
        rows.append({"load_id": load["load_id"], "baseline_median_s": baseline_s,
                     "all_runs_exact": exact,
                     "candidate_median_s": candidate_s, "variant": variant,
                     "speedup": baseline_s / candidate_s,
                     "time_change_percent": 100 * (candidate_s / baseline_s - 1)})
        if variant == "kv_static":
            rows[-1]["kv_static_median_s"] = candidate_s
    return rows


def write_comparison(run, steps, variant_paths=VARIANTS):
    records = {label: [] for label in variant_paths}
    for step in steps:
        if step["name"].startswith("bench-"):
            label = step["name"].rsplit("-", 1)[1]
            records[label].append(json.loads(Path(step["result"]).read_text(encoding="utf-8")))
    identities = {(record.get("git_commit"), record.get("git_branch"))
                  for group in records.values() for record in group}
    if len(identities) != 1 or any(commit is None for commit, branch in identities):
        raise RuntimeError("Cannot combine benchmark results from different or unknown revisions/branches")
    combined = {}
    for label in variant_paths:
        combined[label] = {"status": "completed", "loads": [
            {"load_id": load["load_id"], "runs": [
                row for record in records[label] for item in record["loads"]
                if item["load_id"] == load["load_id"] for row in item["runs"]]}
            for load in records[label][0]["loads"]]}
    rows = []
    for label in variant_paths:
        if label == "baseline":
            continue
        rounds = [benchmark_summary(baseline, candidate, label)
                  for baseline, candidate in zip(records["baseline"], records[label])]
        result = benchmark_summary(combined["baseline"], combined[label], label)
        for row in result:
            row["rounds"] = [dict(round=index + 1, **item) for index, items in enumerate(rounds)
                             for item in items if item["load_id"] == row["load_id"]]
        rows.extend(result)
    by_variant = {(row["load_id"], row["variant"]): row for row in rows}
    for row in rows:
        if row["variant"] == "kv_rope":
            row["speedup_vs_rope"] = (by_variant[row["load_id"], "rope_cache"]["candidate_median_s"]
                                      / row["candidate_median_s"])
            row["speedup_vs_kv"] = (by_variant[row["load_id"], "kv_static"]["candidate_median_s"]
                                    / row["candidate_median_s"])
    (run / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["Median full-workload timings; profiler timings are not benchmark scores.",
             "load | variant | baseline(s) | candidate(s) | speedup | time change | exact"]
    for row in rows:
        lines.append(f"{row['load_id']} | {row['variant']} | {row['baseline_median_s']:.6f} | "
                     f"{row['candidate_median_s']:.6f} | {row['speedup']:.4f}x | "
                     f"{row['time_change_percent']:+.2f}% | {row['all_runs_exact']}")
        for item in row["rounds"]:
            lines.append(f"  round {item['round']}: {item['speedup']:.4f}x, "
                         f"time change {item['time_change_percent']:+.2f}%")
        if row["variant"] == "kv_rope":
            lines.append(f"  combined vs RoPE: {row['speedup_vs_rope']:.4f}x; "
                         f"combined vs KV: {row['speedup_vs_kv']:.4f}x")
    (run / "comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if not all(row["all_runs_exact"] for row in rows):
        raise RuntimeError("Benchmark output mismatch; see comparison and raw results")


def execute(args, run):
    variant_paths = KV_ROPE_VARIANTS if getattr(args, "include_rope", False) else VARIANTS
    manifest = {"purpose": "diagnostic_kv_comparison_not_contest_record",
                "status": "running", "options": vars(args), "source": source_state(), "steps": []}
    if args.profile_only:
        manifest["purpose"] = "diagnostic_kv_profiles_only_no_benchmark"

    def save():
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def verify_source(step, point):
        observed = source_state()
        step[f"source_{point}"] = observed
        if observed != manifest["source"]:
            raise RuntimeError("Source changed during validation (branch, commit or tracked edits). "
                               "Do not switch branches or edit this checkout while tests run; "
                               "this run cannot be used as a matched comparison.")

    save()
    try:
        for name, command, output_root, filename in commands(args, run, variant_paths):
            step = {"name": name, "command": command, "status": "running"}
            manifest["steps"].append(step)
            verify_source(step, "before")
            save()
            run_command(command, run / f"{name}.log")
            verify_source(step, "after")
            # Each stage has a fresh root inside this invocation's unique directory.
            # Never select a previous run by timestamp or fall back to old results.
            outputs = list(output_root.glob(f"*/{filename}"))
            if len(outputs) != 1:
                raise RuntimeError(f"Expected exactly one {filename} under {output_root}, found {len(outputs)}")
            step["result"] = str(outputs[0])
            record = json.loads(outputs[0].read_text(encoding="utf-8"))
            if (record.get("git_commit"), record.get("git_branch")) != (
                    manifest["source"]["commit"], manifest["source"]["branch"]):
                raise RuntimeError(f"Stage recorded a different revision/branch: {outputs[0]}")
            if name.startswith("profile-"):
                check = [sys.executable, str(ROOT / "tools/check_profile_accounting.py"),
                         str(outputs[0].parent)]
                step["accounting_command"] = check
                save()
                run_command(check, run / f"{name}-accounting.log")
                verify_source(step, "after_accounting")
            step["status"] = "completed"
            save()
            benchmarks = [step for step in manifest["steps"] if step["name"].startswith("bench-")]
            if name.startswith("bench-") and len(benchmarks) == len(variant_paths) * args.rounds:
                # Persist timings before profiling, even if collection later fails.
                write_comparison(run, manifest["steps"], variant_paths)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        if manifest["steps"] and manifest["steps"][-1]["status"] == "running":
            manifest["steps"][-1]["status"] = "failed"
        raise
    finally:
        save()
        set_run_permissions(run)
        print(f"KV comparison output: {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--repeat", type=positive, default=5)
    parser.add_argument("--rounds", type=positive, default=2,
                        help="Benchmark rounds, alternating baseline/KV order (default: 2, ABBA)")
    parser.add_argument("--profile-only", action="store_true",
                        help="Run both profiles/accounting in a new directory, without repeating benchmarks")
    parser.add_argument("--include-rope", action="store_true",
                        help="Compare baseline, KV, RoPE, KV+RoPE; reverse order on alternate rounds")
    parser.add_argument("--profile-load", default="load1_b1_l32_g256")
    parser.add_argument("--profile-tokens", type=positive, default=8)
    parser.add_argument("--trace", action="store_true", help="Also export full Chrome traces")
    parser.add_argument("--output-root", default=str(ROOT / "data/kv-validation"))
    args = parser.parse_args()
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text())["loads"]
    selected = next((load for load in loads if load["id"] == args.profile_load), None)
    if selected is None or args.profile_tokens > selected["new_tokens"]:
        parser.error("Select a valid --profile-load and tokens no greater than its new_tokens")
    run = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    print(f"KV comparison output: {run}", flush=True)
    execute(args, run)


if __name__ == "__main__":
    main()
