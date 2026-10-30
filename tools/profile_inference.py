#!/usr/bin/env python3
"""Profile the actual competition generate() calls, separately from scoring."""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from run_storage import create_run_dir, set_run_permissions
from compile_recording import CompileRecorder
from module_report import write_module_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


class ModuleScopes:
    """Annotate module forwards without synchronizing or changing their outputs."""
    def __init__(self, model, torch, record_function):
        self.handles = []
        self.active = []
        self.labels = {}
        if not isinstance(model, torch.nn.Module):
            return
        for name, module in model.named_modules():
            label = f"module::{name or '<root>'} [{type(module).__name__}]"
            self.labels[label] = (name or '<root>', type(module).__name__)

            def before(_module, _inputs, label=label):
                scope = record_function(label)
                scope.__enter__()
                self.active.append(scope)

            def after(_module, _inputs, _output):
                self.active.pop().__exit__(None, None, None)

            self.handles.append(module.register_forward_pre_hook(before))
            self.handles.append(module.register_forward_hook(after, always_call=True))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        while self.active:
            self.active.pop().__exit__(None, None, None)


def metric(event, *names):
    for name in names:
        value = getattr(event, name, None)
        if value is not None:
            return float(value)
    return None


def write_events(path, events, device_requested=True):
    """Times are microseconds; percentages use sums of exclusive times."""
    rows = []
    for event in events:
        rows.append({
            "name": event.key, "calls": event.count,
            "self_cpu_us": metric(event, "self_cpu_time_total"),
            "total_cpu_us": metric(event, "cpu_time_total"),
            "self_device_us": metric(event, "self_device_time_total", "self_cuda_time_total") if device_requested else None,
            "total_device_us": metric(event, "device_time_total", "cuda_time_total") if device_requested else None,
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


def write_device_events(path, events, annotation_names=()):
    """Export actual device activities separately from attributed operator time.

    Device activities may include copies as well as kernels. Never substitute
    a CPU event's duration when device activity capture is unavailable.
    """
    groups = {}
    excluded = 0
    for event in events:
        kind = str(getattr(event, "device_type", "")).split(".")[-1].upper()
        if kind not in {"CUDA", "HIP"}:
            continue
        if event.key in annotation_names:
            excluded += 1
            continue
        duration = event.time_range.elapsed_us()
        key = event.key
        row = groups.setdefault(key, {"name": key, "calls": 0, "total_device_us": 0.0})
        row["calls"] += 1
        row["total_device_us"] += duration
    rows = sorted(groups.values(), key=lambda row: row["total_device_us"], reverse=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "calls", "total_device_us"])
        writer.writeheader()
        writer.writerows(rows)
    return {"device_activity_count": sum(row["calls"] for row in rows),
            "device_activity_sum_us": sum(row["total_device_us"] for row in rows),
            "device_annotation_count_excluded": excluded}


# Exact runtime API names, not a substring heuristic on arbitrary CPU/GPU names.
# Graph launches are separate: one graph call can enqueue multiple kernels.
KERNEL_LAUNCH_APIS = frozenset({
    "hipLaunchKernel", "hipExtModuleLaunchKernel", "hipModuleLaunchKernel",
    "hipLaunchCooperativeKernel", "hipModuleLaunchCooperativeKernel",
    "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel",
})
GRAPH_LAUNCH_APIS = frozenset({"hipGraphLaunch", "cudaGraphLaunch"})


def count_launch_apis(events):
    """Count observed host runtime calls from the existing key_averages result."""
    kernel, graph = {}, {}
    for event in events:
        if str(getattr(event, "device_type", "")).split(".")[-1].upper() != "CPU":
            continue
        name = event.key
        target = kernel if name in KERNEL_LAUNCH_APIS else graph if name in GRAPH_LAUNCH_APIS else None
        if target is not None:
            target[name] = target.get(name, 0) + event.count
    return {
        "kernel_launch_api_count": sum(kernel.values()),
        "kernel_launch_api_counts": dict(sorted(kernel.items())),
        "graph_launch_api_count": sum(graph.values()),
        "graph_launch_api_counts": dict(sorted(graph.items())),
        "launch_api_status": "observed" if kernel or graph else "not_observed",
        "launch_api_count_basis": "Observed CPU runtime API calls from key_averages; "
                                  "not device kernel activities or successful launches. "
                                  "Unlisted APIs are not counted; no calls observed does not prove zero launches.",
    }


class Progress:
    """Persist the active phase before entering potentially blocking native code."""
    def __init__(self, run, metadata):
        self.run, self.metadata = run, metadata
        self.row = None

    def save(self):
        (self.run / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8")

    @contextmanager
    def phase(self, name):
        target = self.row if self.row is not None else self.metadata
        target["current_phase"] = name
        target["phase_started_utc"] = datetime.now(timezone.utc).isoformat()
        self.save()
        label = target.get("id", "setup")
        print(f"[{label}] BEGIN {name}", flush=True)
        started = time.perf_counter()
        try:
            yield
        except BaseException:
            target.setdefault("failed_phase", name)
            raise
        finally:
            elapsed = time.perf_counter() - started
            target.setdefault("phase_times_s", {})[name] = elapsed
            self.save()
            print(f"[{label}] END {name}: {elapsed:.6f}s", flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def compare_outputs(outputs, reference, batch, tokens):
    outputs = contest.validate_outputs(outputs, batch, tokens)
    # Short windows compare only the corresponding reference suffix prefix.
    same = sum(a == b for actual, expected in zip(outputs, reference)
               for a, b in zip(actual, expected[:tokens]))
    return {"same": same, "total": batch * tokens,
            "consistency_rate": same / (batch * tokens)}


def profile_load(solution, load, tokens, args, torch, device, progress, profile, record_function, activities,
                 recorder=None):
    row = progress.row
    recorder = recorder if recorder is not None else CompileRecorder(solution)
    row['compile_calls'] = []
    batch = int(load["batch_size"])

    def reset():
        if hasattr(solution, "reset"):
            solution.reset()

    with progress.phase("warmup"):
        reset()
        ticket = recorder.begin(row['id'], 'warmup', 1)
        warmup_start = time.perf_counter()
        warmup = solution.generate(load["warmup_prefixes"], tokens)
        contest.synchronize(device, torch)
        warmup_elapsed = time.perf_counter() - warmup_start
        contest.validate_outputs(warmup, batch, tokens)
        row['compile_calls'].append(recorder.finish(ticket, elapsed_s=warmup_elapsed))

    if args.measure_unprofiled:
        with progress.phase("unprofiled_prepare"):
            reset()
            contest.synchronize(device, torch)
        ticket = recorder.begin(row['id'], 'unprofiled', 1)
        with progress.phase("unprofiled_generate_and_sync"):
            started = time.perf_counter()
            normal = solution.generate(load["prefixes"], tokens)
            contest.synchronize(device, torch)
            row["unprofiled_wall_time_s"] = time.perf_counter() - started
        row['compile_calls'].append(recorder.finish(ticket, elapsed_s=row['unprofiled_wall_time_s']))
        row["unprofiled_consistency"] = compare_outputs(normal, load["reference_outputs"], batch, tokens)

    scopes = None
    try:
        with progress.phase("profile_prepare"):
            reset()
            contest.synchronize(device, torch)
            if args.module_scopes:
                scopes = ModuleScopes(getattr(solution, "model", None), torch, record_function)
                if not scopes.handles:
                    print("WARNING: solution.model is not a torch.nn.Module; module scopes unavailable.",
                          file=sys.stderr, flush=True)
            row["module_scopes"] = bool(scopes and scopes.handles)
        with progress.phase("profiler_initialization"):
            prof = profile(activities=activities)
        with progress.phase("profiler_start"):
            prof.start()
        try:
            with progress.phase("profile_initial_synchronize"):
                contest.synchronize(device, torch)
            ticket = recorder.begin(row['id'], 'profiled', 1)
            with record_function("contest_generate"):
                with progress.phase("generate"):
                    started = time.perf_counter()
                    outputs = solution.generate(load["prefixes"], tokens)
                    generate_s = time.perf_counter() - started
                with progress.phase("dcu_synchronize"):
                    started = time.perf_counter()
                    contest.synchronize(device, torch)
                    sync_s = time.perf_counter() - started
            # Phase logging/persistence is excluded, unlike phase_times_s.
            row["profiled_wall_time_s"] = generate_s + sync_s
        finally:
            with progress.phase("profiler_stop_and_collect"):
                prof.stop()
        row['compile_calls'].append(recorder.finish(ticket, elapsed_s=row['profiled_wall_time_s']))
    except BaseException as exc:
        record = recorder.finish_pending(error=exc)
        if record is not None:
            row['compile_calls'].append(record)
        raise
    finally:
        if scopes is not None:
            scopes.close()

    with progress.phase("validate_outputs"):
        row.update(compare_outputs(outputs, load["reference_outputs"], batch, tokens))
    with progress.phase("key_averages"):
        events = prof.key_averages()
    with progress.phase("csv_write"):
        row.update(write_events(progress.run / f"{row['id']}.csv", events,
                                device_requested=args.activities != "cpu"))
        row.update(count_launch_apis(events))
    labels = scopes.labels if scopes is not None else {}
    if args.activities != "cpu" or args.module_report:
        with progress.phase("events_access"):
            native_events = prof.events()  # Reuse the tree cached by key_averages().
    if args.activities != "cpu":
        with progress.phase("device_events_and_csv"):
            row.update(write_device_events(progress.run / f"{row['id']}.device.csv", native_events,
                                           set(labels) | {"contest_generate"}))
        row["device_activity_status"] = "recorded" if row["device_activity_count"] else "unavailable"
        if not row["device_activity_count"]:
            print("WARNING: no raw DCU device activities captured; attributed operator time alone "
                  "does not prove kernel tracing is available.", file=sys.stderr, flush=True)
    row["device_timing_status"] = (
        "not_requested" if args.activities == "cpu" else
        "recorded" if row["self_device_sum_us"] > 0 else "missing_or_zero")
    if args.activities != "cpu" and row["device_timing_status"] != "recorded":
        print("WARNING: device profiling requested but no positive device time recorded; "
              "DCU kernel timings unavailable. Inspect this build's Kineto/ROCTracer support.",
              file=sys.stderr, flush=True)
    if args.measure_unprofiled:
        normal_s = row["unprofiled_wall_time_s"]
        row["profiled_to_unprofiled_wall_ratio"] = row["profiled_wall_time_s"] / normal_s if normal_s else None
    if args.module_report:
        with progress.phase("module_report"):
            kineto = getattr(getattr(prof, "profiler", None), "kineto_results", None)
            raw_events = kineto.events() if args.activities != "cpu" and kineto is not None else None
            row["module_report"] = write_module_report(
                progress.run, row["id"], native_events, labels, raw_events,
                args.activities != "cpu", args.module_sort, args.module_top,
                args.module_expand, args.module_kernels)
    if args.trace:
        with progress.phase("chrome_trace_export"):
            prof.export_chrome_trace(str(progress.run / f"{row['id']}.trace.json"))
    row["status"] = "completed"
    progress.save()
    print(f"{row['id']}: {row['scope']}, profiled wall={row['profiled_wall_time_s']:.3f}s, "
          f"match={row['same']}/{row['total']}, device timing={row['device_timing_status']}", flush=True)
    print(f"  Kernel launch API calls: {row['kernel_launch_api_count']} "
          f"({row['launch_api_status']}); graph launch API calls: {row['graph_launch_api_count']}; "
          "host calls, not device kernel activities", flush=True)
    for name, count in row['kernel_launch_api_counts'].items():
        print(f"    {name}: {count}", flush=True)
    for name, count in row['graph_launch_api_counts'].items():
        print(f"    {name}: {count} (graph)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="baseline", help="Directory containing solution.py")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--load", action="append", help="Load ID; repeat to select several (default: all)")
    parser.add_argument("--output-root", default=str(ROOT / "data" / "profiles"))
    parser.add_argument("--trace", action="store_true", help="Export full Chrome traces (may be very large)")
    modules = parser.add_mutually_exclusive_group()
    modules.add_argument("--module-scopes", dest="module_scopes", action="store_true",
                         help="Enable module forward annotations (legacy default)")
    modules.add_argument("--no-module-scopes", dest="module_scopes", action="store_false",
                         help="Disable module forward annotations")
    parser.set_defaults(module_scopes=True)
    parser.add_argument("--activities", choices=("cpu", "cpu+cuda"), default="cpu+cuda",
                        help="Profiler collection only; inference still runs on DCU")
    parser.add_argument("--profile-tokens", type=positive,
                        help="Diagnostic short generation including prefill; must not exceed load new_tokens")
    parser.add_argument("--measure-unprofiled", action="store_true",
                        help="Also time one synchronized call with identical inputs/tokens, without profiler/hooks")
    parser.add_argument("--module-report", action="store_true",
                        help="Write native event-based module reports (requires module scopes)")
    parser.add_argument("--module-sort", choices=("dcu_self", "dcu_total", "cpu_self", "cpu_total", "calls"),
                        default="dcu_self", help="Module hotspot sort (default: dcu_self)")
    parser.add_argument("--module-top", type=positive, default=30, help="Number of module categories to print")
    parser.add_argument("--module-expand", help="Also write a detailed subtree for this exact module path")
    parser.add_argument("--module-kernels", action="store_true",
                        help="Show full device activity names in tree.txt (always saved in hierarchy.csv)")
    args = parser.parse_args()
    if args.module_report and not args.module_scopes:
        parser.error("--module-report requires --module-scopes")
    if (args.module_expand or args.module_kernels) and not args.module_report:
        parser.error("--module-expand/--module-kernels require --module-report")
    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer
    from torch.profiler import ProfilerActivity, profile, record_function

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("Profiling requires a DCU PyTorch HIP environment and a cuda device")
    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text(encoding="utf-8"))["loads"]
    selected = set(args.load or [])
    unknown = selected - {str(load["id"]) for load in loads}
    if unknown:
        parser.error(f"Unknown load IDs: {sorted(unknown)}")
    loads = [load for load in loads if not selected or str(load["id"]) in selected]
    if args.profile_tokens and any(args.profile_tokens > int(load["new_tokens"]) for load in loads):
        parser.error("--profile-tokens must not exceed new_tokens of any selected load")
    run = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    print(f"Profile output: {run}", flush=True)
    submission = Path(args.submission).expanduser().resolve()
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    git_branch = subprocess.run(["git", "-C", str(ROOT), "branch", "--show-current"], capture_output=True, text=True)
    git_status = subprocess.run(["git", "-C", str(ROOT), "status", "--short", "--branch"], capture_output=True, text=True)
    metadata = {"purpose": "diagnostic_profile_not_benchmark", "submission": str(submission),
                "git_commit": git.stdout.strip() or None, "git_branch": git_branch.stdout.strip() or None,
                "git_status": git_status.stdout, "options": vars(args),
                "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "hip": torch.version.hip,
                "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "loads": []}
    progress = Progress(run, metadata)
    recorder = None
    progress.save()
    try:
        with progress.phase("profiler_capabilities"):
            supported = torch.profiler.supported_activities()
            metadata["supported_activities"] = sorted(str(activity) for activity in supported)
            metadata["kineto_available"] = torch.profiler.kineto_available()
            metadata["torch_build_config"] = torch.__config__.show()
            activities = [ProfilerActivity.CPU]
            if args.activities == "cpu+cuda":
                activities.append(ProfilerActivity.CUDA)
            if not set(activities).issubset(supported):
                raise RuntimeError("Requested profiler activities unavailable. See metadata.json; "
                                   "use --activities cpu for a CPU collection diagnostic on DCU. "
                                   "No automatic fallback was performed.")
        with progress.phase("model_load_and_sync"):
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            solution = contest.load_solution(submission, assets / "checkpoints/progen2-medium", tokenizer_path, args.device)
            contest.synchronize(device, torch)
        recorder = CompileRecorder(solution)
        metadata['solution_metadata'] = getattr(solution, 'metadata', None)
        for load in loads:
            batch, length, full_tokens = (int(load[k]) for k in ("batch_size", "prefix_tokens", "new_tokens"))
            tokens = args.profile_tokens or full_tokens
            row = {"id": str(load["id"]), "status": "running", "benchmark_new_tokens": full_tokens,
                   "profile_new_tokens": tokens, "scope": "short_window_diagnostic" if tokens < full_tokens else "full_generate",
                   "reference_comparison": "prefix_only" if tokens < full_tokens else "full"}
            metadata["loads"].append(row)
            progress.row = row
            print(f"[{row['id']}] {row['scope']}: B={batch}, L={length}, G={tokens}; "
                  "profiling times are not benchmark scores", flush=True)
            with progress.phase("validate_inputs"):
                for prefixes in (load["warmup_prefixes"], load["prefixes"]):
                    contest.validate_prefixes(tokenizer, prefixes, batch, length)
                contest.validate_outputs(load["reference_outputs"], batch, full_tokens)
            profile_load(solution, load, tokens, args, torch, device, progress, profile, record_function, activities,
                         recorder=recorder)
            metadata['compile_recording'] = recorder.summary()
        metadata["status"] = "completed"
    except BaseException as exc:
        if recorder is not None:
            recorder.finish_pending(error=exc)
            metadata['compile_recording'] = recorder.summary()
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["traceback"] = traceback.format_exc()
        if progress.row is not None:
            progress.row["status"] = "failed"
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        progress.save()
        set_run_permissions(run)
        print(f"Saved profile: {run}", flush=True)


if __name__ == "__main__":
    main()
