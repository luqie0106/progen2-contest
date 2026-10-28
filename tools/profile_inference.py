#!/usr/bin/env python3
"""Profile the actual competition generate() calls, separately from scoring."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from run_storage import create_run_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


class ModuleScopes:
    """Annotate module forwards without synchronizing or changing their outputs."""
    def __init__(self, model, torch, record_function):
        self.handles = []
        self.active = []
        if not isinstance(model, torch.nn.Module):
            return
        for name, module in model.named_modules():
            label = f"module::{name or '<root>'} [{type(module).__name__}]"

            def before(_module, _inputs, label=label):
                scope = record_function(label)
                scope.__enter__()
                self.active.append(scope)

            def after(_module, _inputs, _output):
                self.active.pop().__exit__(None, None, None)

            self.handles.append(module.register_forward_pre_hook(before))
            self.handles.append(module.register_forward_hook(after))

    def close(self):
        for handle in self.handles:
            handle.remove()
        while self.active:
            self.active.pop().__exit__(None, None, None)


def metric(event, *names):
    for name in names:
        value = getattr(event, name, None)
        if value is not None:
            return float(value)
    return None


def write_events(path, events):
    """Times are microseconds; percentages use sums of exclusive times."""
    rows = []
    for event in events:
        rows.append({
            "name": event.key, "calls": event.count,
            "self_cpu_us": metric(event, "self_cpu_time_total"),
            "total_cpu_us": metric(event, "cpu_time_total"),
            "self_device_us": metric(event, "self_device_time_total", "self_cuda_time_total"),
            "total_device_us": metric(event, "device_time_total", "cuda_time_total"),
        })
    cpu_sum = sum(row["self_cpu_us"] or 0 for row in rows)
    device_sum = sum(row["self_device_us"] or 0 for row in rows)
    for row in rows:
        for kind, denominator in (("cpu", cpu_sum), ("device", device_sum)):
            for scope in ("self", "total"):
                value = row[f"{scope}_{kind}_us"]
                row[f"{scope}_{kind}_pct"] = 100 * value / denominator if value is not None and denominator else None
    fields = ["name", "calls", "self_cpu_us", "self_cpu_pct", "total_cpu_us", "total_cpu_pct",
              "self_device_us", "self_device_pct", "total_device_us", "total_device_pct"]
    rows.sort(key=lambda row: row["self_device_us"] or 0, reverse=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return {"self_cpu_sum_us": cpu_sum, "self_device_sum_us": device_sum, "event_count": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="baseline", help="Directory containing solution.py")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--load", action="append", help="Load ID; repeat to select several (default: all)")
    parser.add_argument("--output-root", default=str(ROOT / "data" / "profiles"))
    parser.add_argument("--trace", action="store_true", help="Export full Chrome traces (may be very large)")
    parser.add_argument("--no-module-scopes", action="store_true", help="Disable module forward annotations")
    args = parser.parse_args()
    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer
    from torch.profiler import ProfilerActivity, profile, record_function

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("Profiling requires a DCU PyTorch HIP environment and a cuda device")
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("This PyTorch build does not support device profiling; use a Kineto-enabled DCU build")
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
    print(f"Profile output: {run}", flush=True)
    submission = Path(args.submission).expanduser().resolve()
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    git_branch = subprocess.run(["git", "-C", str(ROOT), "branch", "--show-current"], capture_output=True, text=True)
    git_status = subprocess.run(["git", "-C", str(ROOT), "status", "--short", "--branch"], capture_output=True, text=True)
    metadata = {"submission": str(submission), "git_commit": git.stdout.strip() or None,
                "git_branch": git_branch.stdout.strip() or None,
                "git_status": git_status.stdout,
                "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "hip": torch.version.hip,
                "started_utc": datetime.now(timezone.utc).isoformat(), "loads": []}
    (run / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    solution = contest.load_solution(submission, assets / "checkpoints/progen2-medium", tokenizer_path, args.device)
    contest.synchronize(device, torch)
    for load in loads:
        load_id = str(load["id"])
        if selected and load_id not in selected:
            continue
        batch, length, tokens = (int(load[k]) for k in ("batch_size", "prefix_tokens", "new_tokens"))
        for prefixes in (load["warmup_prefixes"], load["prefixes"]):
            contest.validate_prefixes(tokenizer, prefixes, batch, length)
        contest.validate_outputs(load["reference_outputs"], batch, tokens)
        print(f"Profiling {load_id}: warmup then full generate", flush=True)
        if hasattr(solution, "reset"):
            solution.reset()
        warmup = solution.generate(load["warmup_prefixes"], tokens)
        contest.validate_outputs(warmup, batch, tokens)
        contest.synchronize(device, torch)
        if hasattr(solution, "reset"):
            solution.reset()
        contest.synchronize(device, torch)
        scopes = ModuleScopes(getattr(solution, "model", None), torch, record_function) if not args.no_module_scopes else None
        if scopes is not None and not scopes.handles:
            print("WARNING: solution.model is not a torch.nn.Module; module scopes unavailable.", file=sys.stderr, flush=True)
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                contest.synchronize(device, torch)
                start = time.perf_counter()
                with record_function("contest_generate"):
                    outputs = solution.generate(load["prefixes"], tokens)
                    contest.synchronize(device, torch)
                elapsed = time.perf_counter() - start
        finally:
            if scopes is not None:
                scopes.close()
        outputs = contest.validate_outputs(outputs, batch, tokens)
        same = sum(a == b for actual, expected in zip(outputs, load["reference_outputs"]) for a, b in zip(actual, expected))
        stats = write_events(run / f"{load_id}.csv", prof.key_averages())
        if args.trace:
            prof.export_chrome_trace(str(run / f"{load_id}.trace.json"))
        stats.update({"id": load_id, "profiled_wall_time_s": elapsed,
                      "module_scopes": bool(scopes and scopes.handles), "same": same,
                      "total": batch * tokens, "consistency_rate": same / (batch * tokens)})
        metadata["loads"].append(stats)
        (run / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if not stats["self_device_sum_us"]:
            print("WARNING: no device time was recorded; inspect DCU/Kineto profiling support.", file=sys.stderr, flush=True)
        print(f"{load_id}: profiled wall={elapsed:.3f}s, match={same}/{batch * tokens}", flush=True)
    print(f"Saved profile: {run}")


if __name__ == "__main__":
    main()
