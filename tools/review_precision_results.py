#!/usr/bin/env python3
"""Offline review of explicit result.json files; never performs inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def review(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows, issues = [], []
    for load in data["loads"]:
        runs = load.get("runs", [load] if "time_s" in load else [])
        if not runs:
            raise ValueError(f"{path}: unsupported run schema for {load['load_id']}")
        times = []
        for index, run in enumerate(runs, 1):
            time = float(run["time_s"])
            same, total = run["same"], run["total"]
            if not math.isfinite(time) or time <= 0 or not isinstance(same, int) or not isinstance(total, int) or not 0 <= same <= total or total <= 0:
                raise ValueError(f"{path}: invalid timing/counts")
            expected_total = load["batch_size"] * load["new_tokens"]
            if total != expected_total:
                raise ValueError(f"{path}: total {total} != workload size {expected_total}")
            rate = same / total
            for key, expected in (("consistency_rate", rate), ("exact_match", same == total)):
                if key in run and run[key] != expected:
                    issues.append(f"{load['load_id']} run {index}: stored {key} disagrees with counts")
            rows.append({"load_id": load["load_id"], "iteration": run.get("iteration", index),
                         "time_s": time, "same": same, "total": total, "consistency_rate": rate,
                         "exact_match": same == total})
            times.append(time)
        # Keep individual runs. Median timing is independent of token agreement.
        rows.append({"load_id": load["load_id"], "timing_summary": {
            "count": len(times), "median_s": statistics.median(times),
            "mean_s": statistics.mean(times), "min_s": min(times), "max_s": max(times)}})
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": rows, "issues": issues,
            "evidence_limit": "Rates recomputed from saved counts; outputs and clock measurements not independently verified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Explicit files, in group order; no automatic latest-run selection")
    parser.add_argument("--probe", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = {"status": "offline_saved_counts_review", "expected_groups": 6,
              "provided_result_files": len(args.results), "results": [review(p.resolve()) for p in args.results],
              "gemm_probes": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                               "status": "archived_only_requires_semantic_review"} for p in args.probe]}
    # Exclusive creation prevents overwriting a prior review.
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
