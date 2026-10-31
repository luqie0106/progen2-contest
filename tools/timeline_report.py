"""Offline CPU/HIP timeline accounting; no device ownership inferred by GPU time."""
from collections import Counter, defaultdict
from bisect import bisect_right
import json
from pathlib import Path
import statistics
import math

from profile_inference import KERNEL_LAUNCH_APIS, GRAPH_LAUNCH_APIS

DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}


def merged_intervals(intervals, window):
    left, right = window
    merged = []
    for start, end in sorted((max(left, a), min(right, b)) for a, b in intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def union_duration(intervals, window):
    left, right = window
    merged = merged_intervals(intervals, window)
    gaps = []
    cursor = left
    for start, end in merged:
        if start > cursor:
            gaps.append(start - cursor)
        cursor = end
    if cursor < right:
        gaps.append(right - cursor)
    return sum(b - a for a, b in merged), gaps


def interval(event):
    return event["ts"], event["ts"] + event["dur"]


def contains(outer, inner):
    return (outer["pid"] == inner["pid"] and outer["tid"] == inner["tid"]
            and outer["ts"] <= inner["ts"]
            and inner["ts"] + inner["dur"] <= outer["ts"] + outer["dur"] + .01)


def phase_name(scope):
    return "prefill" if scope["name"] == "timeline.forward.prefill" else "decode"


def window_metrics(events, window):
    events = [e for e in events if e["ts"] < window[1] and e["ts"] + e["dur"] > window[0]]
    kernels = [e for e in events if e["cat"] == "kernel"]
    busy, gaps = union_duration([interval(e) for e in kernels], window)
    any_busy, _ = union_duration([interval(e) for e in events], window)
    observed = window[1] - window[0]
    return dict(window_start_us=window[0], window_end_us=window[1], observed_us=observed,
                kernel_activity_count=len(kernels), kernel_duration_sum_us=sum(
                    min(e["ts"] + e["dur"], window[1]) - max(e["ts"], window[0]) for e in kernels),
                kernel_busy_union_us=busy, any_device_busy_union_us=any_busy,
                kernel_timeline_idle_ratio=(observed - busy) / observed if observed > 0 else None,
                any_device_timeline_idle_ratio=(observed - any_busy) / observed if observed > 0 else None,
                kernel_gap_count=len(gaps), kernel_gap_max_us=max(gaps, default=0),
                device_activity_counts=dict(Counter(e["cat"] for e in events)))


def analyze(trace, batch, tokens):
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and "ts" in e and "dur" in e]
    roots = [e for e in events if e.get("cat") == "user_annotation" and e["name"] == "timeline.generate"]
    if len(roots) != 1:
        raise ValueError("Expected exactly one explicit timeline.generate scope")
    root = roots[0]
    scopes = [e for e in events if e.get("cat") == "user_annotation"
              and e["name"].startswith("timeline.forward.") and contains(root, e)]
    counts = Counter(phase_name(e) for e in scopes)
    if counts != Counter(prefill=1, decode=tokens - 1):
        raise ValueError(f"Unexpected model-forward phases: {counts}")
    runtime = [e for e in events if e.get("cat") in ("cuda_runtime", "hip_runtime")
               and e["pid"] == root["pid"] and root["ts"] <= e["ts"]
               and e["ts"] + e["dur"] <= root["ts"] + root["dur"] + .01]
    by_correlation = defaultdict(list)
    for event in runtime:
        correlation = event.get("args", {}).get("correlation")
        if correlation is not None:
            by_correlation[correlation].append(event)

    def owner(cpu):
        if cpu["tid"] != root["tid"]:
            return "other_cpu_thread"
        candidates = [scope for scope in scopes if contains(scope, cpu)]
        if len(candidates) > 1:
            raise ValueError("Overlapping explicit CPU forward scopes")
        return phase_name(candidates[0]) if candidates else "outside_forward"

    devices, identities, duplicates, missing_identity = [], set(), 0, 0
    for event in events:
        if event.get("cat") not in DEVICE_CATEGORIES:
            continue
        args = event.get("args", {})
        identity = (event["cat"], args.get("device"), args.get("stream"), args.get("correlation"),
                    event["ts"], event["dur"], event["name"])
        identifiable = all(args.get(field) is not None for field in ("device", "stream", "correlation"))
        if not identifiable:
            missing_identity += 1
        if identifiable and identity in identities:
            duplicates += 1
            continue
        if identifiable:
            identities.add(identity)
        devices.append(event)
    if not devices or not any(e["cat"] == "kernel" for e in devices):
        raise ValueError("No captured device kernels; no timeline utilization claim is available")
    device_ids = {e.get("args", {}).get("device") for e in devices}
    if len(device_ids) != 1 or None in device_ids:
        raise ValueError("Require one explicit device; cannot union activity across devices")
    groups = defaultdict(list)
    linked_cpu = {}
    links = Counter()
    for event in devices:
        matches = by_correlation.get(event.get("args", {}).get("correlation"), [])
        if len(matches) == 1:
            linked_cpu[id(event)] = matches[0]
            groups[owner(matches[0])].append(event)
            links["unique_runtime"] += 1
        else:
            links["missing_runtime" if not matches else "ambiguous_runtime"] += 1
            groups["unattributed"].append(event)

    whole = window_metrics(devices, interval(root))
    whole["kernel_activities_per_generated_step"] = whole["kernel_activity_count"] / tokens if not missing_identity else None
    whole["kernel_activities_per_generated_character"] = whole["kernel_activity_count"] / (batch * tokens) if not missing_identity else None
    whole["window_basis"] = "explicit CPU generate scope including final device synchronize; aligned trace clock"
    kernel_events = [e for e in devices if e["cat"] == "kernel"]
    kernel_intervals = merged_intervals([interval(e) for e in kernel_events], interval(root))
    kernels_at_start = defaultdict(list)
    for event in kernel_events:
        kernels_at_start[event["ts"]].append(event)
    other_intervals = merged_intervals([interval(e) for e in devices if e["cat"] != "kernel"], interval(root))
    other_starts = [a for a, b in other_intervals]
    prefix = [0]
    for a, b in other_intervals:
        prefix.append(prefix[-1] + b - a)

    def other_coverage_before(value):
        index = bisect_right(other_starts, value) - 1
        if index < 0:
            return 0
        a, b = other_intervals[index]
        return prefix[index] + min(value, b) - a

    gaps = []
    for before, after in zip(kernel_intervals, kernel_intervals[1:]):
        left, right = before[1], after[0]
        next_events = kernels_at_start[right]
        cpu = linked_cpu.get(id(next_events[0])) if len(next_events) == 1 else None
        relation = ("unavailable" if cpu is None else
                    "next_launch_started_after_gap_start" if cpu["ts"] >= left else
                    "next_launch_returned_before_gap_start" if cpu["ts"] + cpu["dur"] <= left else
                    "next_launch_overlaps_gap_start")
        other_busy = other_coverage_before(right) - other_coverage_before(left)
        gaps.append(dict(start_us=left, end_us=right, duration_us=right-left,
                         next_launch_relation=relation, other_device_busy_us=other_busy,
                         no_captured_device_activity_us=right-left-other_busy))
    relations = Counter(gap["next_launch_relation"] for gap in gaps)
    launch_end_to_start = [e["ts"] - (linked_cpu[id(e)]["ts"] + linked_cpu[id(e)]["dur"])
                           for e in kernel_events if id(e) in linked_cpu
                           and linked_cpu[id(e)]["name"] in KERNEL_LAUNCH_APIS]
    outside = sum(not (root["ts"] <= e["ts"] and e["ts"] + e["dur"] <= root["ts"] + root["dur"] + .01)
                  for e in devices)
    phases = {}
    for name, activity in groups.items():
        window = min(e["ts"] for e in activity), max(e["ts"] + e["dur"] for e in activity)
        # Token-selection/copy kernels can run between forward kernels. Include
        # all device work in this window when measuring actual timeline gaps;
        # keep ownership/density separate rather than calling other work idle.
        values = window_metrics(devices, window)
        owned = window_metrics(activity, window)
        values["owned_kernel_activity_count"] = owned["kernel_activity_count"]
        values["owned_kernel_duration_sum_us"] = owned["kernel_duration_sum_us"]
        values["window_basis"] = "envelope of device events linked to this phase; excludes outer leading/trailing host time"
        steps = 1 if name == "prefill" else tokens - 1 if name == "decode" else None
        values["owned_kernel_activities_per_generated_step"] = owned["kernel_activity_count"] / steps if steps and not missing_identity else None
        phases[name] = values
    launches, graphs, syncs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for event in runtime:
        name = event["name"]
        group = owner(event)
        if name in KERNEL_LAUNCH_APIS:
            launches[group][name] += 1
        if name in GRAPH_LAUNCH_APIS:
            graphs[group][name] += 1
        if name in {"hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize",
                    "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize",
                    "hipMemcpyWithStream", "cudaMemcpy"}:
            syncs[group][name] += 1
    complete = (not links["missing_runtime"] and not links["ambiguous_runtime"] and not outside and not missing_identity
                and not groups["other_cpu_thread"] and "prefill" in phases and "decode" in phases)
    return dict(status="complete" if complete else "partial", device=list(device_ids)[0],
                generated_steps=tokens, batch_size=batch, whole=whole, phases=phases,
                phase_forward_counts=dict(counts), phase_cpu_scope_wall_us={
                    name: sum(e["dur"] for e in scopes if phase_name(e) == name) for name in counts},
                runtime_links=dict(links), device_events_outside_generate=outside,
                duplicate_device_records_excluded=duplicates,
                records_missing_device_identity_fields=missing_identity,
                captured_device_activity_count=len(devices),
                inter_kernel_gaps=dict(count=len(gaps), relation_counts=dict(relations),
                    duration_us_by_relation={name: sum(g["duration_us"] for g in gaps if g["next_launch_relation"] == name)
                                             for name in relations},
                    largest=sorted(gaps, key=lambda g: g["duration_us"], reverse=True)[:20]),
                launch_api_end_to_kernel_start=dict(sample_count=len(launch_end_to_start),
                    median_us=statistics.median(launch_end_to_start) if launch_end_to_start else None,
                    negative_count=sum(value < 0 for value in launch_end_to_start),
                    meaning="Signed aligned-clock separation, not pure queue latency; a kernel can start before its launch API returns."),
                host_kernel_launch_api_counts={name: dict(values) for name, values in launches.items()},
                host_graph_launch_api_counts={name: dict(values) for name, values in graphs.items()},
                host_sync_or_blocking_copy_counts={name: dict(values) for name, values in syncs.items()},
                limitations=["Captured timeline gaps are not hardware HCU utilization or proof of CPU causality.",
                             "complete covers identified captured records only; it cannot prove the collector lost no activities.",
                             "Device phase ownership uses explicit correlation to a unique CPU runtime, then synchronous CPU scope nesting.",
                             "Phase envelopes and whole-generation windows have different boundaries; do not add their idle ratios.",
                             "Phase-window idle uses all device work in the envelope, including interleaved outside_forward work; owned counts are separate.",
                             "Prefill/Decode contain only model forward; token selection and output conversion are outside_forward.",
                             "CPU scopes are wall time, not CPU busy time. No memory-bandwidth counter was collected."])


def equivalent(left, right):
    """Allow insignificant cross-Python floating summation differences only."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    if isinstance(left, float) or isinstance(right, float):
        return (isinstance(left, (int, float)) and isinstance(right, (int, float))
                and math.isclose(left, right, rel_tol=1e-15, abs_tol=1e-8))
    return left == right


def check_run(run):
    metadata = json.loads((run / "metadata.json").read_text())
    recalculated = analyze(json.loads((run / "timeline.trace.json").read_text()),
                           metadata["batch_size"], metadata["profile_tokens"])
    saved = json.loads((run / "timeline.json").read_text())
    comparisons = metadata["controls"] + [metadata["sampled_control"], metadata["profile_consistency"]]
    expected = metadata["batch_size"] * metadata["profile_tokens"]
    passed = (metadata["status"] == "completed" and equivalent(saved, recalculated)
              and len(metadata["controls"]) == 3
              and all(row["same"] == row["total"] == expected for row in comparisons))
    return dict(run=str(run), passed=passed, attribution=recalculated["status"],
                runtime_links=recalculated["runtime_links"])


def compare_pair(root):
    files = sorted(root.glob("*/*/*/metadata.json"))
    if not files:
        raise ValueError("No capture metadata in this exact pair directory")
    versions, environments, configurations = set(), set(), set()
    groups = defaultdict(dict)
    rows = []
    for path in files:
        check = check_run(path.parent)
        if not check["passed"]:
            raise ValueError(f"Offline check failed: {path}")
        meta = json.loads(path.read_text())
        report = json.loads((path.parent / "timeline.json").read_text())
        options = meta["options"]
        versions.add(tuple(sorted(meta["source"].items())))
        environments.add((meta["torch"], meta["hip"], meta["device_name"], meta["cpu_threads"],
                          meta["cpu_interop_threads"], tuple(sorted(meta["thread_environment"].items())),
                          tuple(sorted(meta["runtime_environment"].items())), tuple(meta["cpu_affinity"] or []),
                          meta["float32_matmul_precision"], meta["matmul_allow_tf32"]))
        configurations.add((options["tokens"], options["modules"], options["with_stack"], options["device"]))
        load, submission = options["load"], options["submission"]
        if submission in groups[load]:
            raise ValueError(f"Duplicate capture for {load}/{submission}")
        row = dict(load=load, submission=submission, run=str(path.parent), attribution=report["status"],
                   unprofiled_median_wall_s=statistics.median(x["wall_s"] for x in meta["controls"]),
                   main_thread_cpu_per_wall=statistics.median(x["main_thread_cpu_per_wall"] for x in meta["controls"]),
                   process_cpu_per_wall=statistics.median(x["process_cpu_per_wall"] for x in meta["controls"]),
                   kernel_activity_count=report["whole"]["kernel_activity_count"],
                   unique_kernel_counts_available=not report["records_missing_device_identity_fields"],
                   host_kernel_launch_api_count=sum(sum(v.values()) for v in report["host_kernel_launch_api_counts"].values()),
                   kernel_timeline_idle_ratio=report["whole"]["kernel_timeline_idle_ratio"],
                   any_device_timeline_idle_ratio=report["whole"]["any_device_timeline_idle_ratio"],
                   inter_kernel_gaps=report["inter_kernel_gaps"], phases=report["phases"])
        row["profile_generate_wall_s"] = report["whole"]["observed_us"] / 1e6
        row["profile_to_control_wall_ratio"] = row["profile_generate_wall_s"] / row["unprofiled_median_wall_s"]
        if "wall_s" in meta["sampled_control"]:
            row["sampled_to_control_wall_ratio"] = meta["sampled_control"]["wall_s"] / row["unprofiled_median_wall_s"]
        row["sampled_phase_cpu_times"] = meta.get("sampled_phase_cpu_times", {})
        groups[load][submission] = row
        rows.append(row)
    if len(versions) != 1 or len(environments) != 1 or len(configurations) != 1:
        raise ValueError("Mixed source/environment/capture configuration; cannot compare")
    comparisons = []
    for load, variants in groups.items():
        if set(variants) != {"baseline", "rope_sdpa"}:
            raise ValueError(f"Missing baseline or rope_sdpa for {load}")
        baseline, candidate = variants["baseline"], variants["rope_sdpa"]
        comparisons.append(dict(load=load,
            diagnostic_control_time_change_percent=100 * (candidate["unprofiled_median_wall_s"] / baseline["unprofiled_median_wall_s"] - 1),
            kernel_activity_change_percent=(100 * (candidate["kernel_activity_count"] / baseline["kernel_activity_count"] - 1)
                if baseline["unique_kernel_counts_available"] and candidate["unique_kernel_counts_available"] else None)))
    result = dict(purpose="matched_short_cpu_hcu_diagnostic_not_benchmark", captures=rows, comparisons=comparisons,
                  limitations=["Timeline idle ratios are from instrumented captures, not HCU hardware utilization.",
                               "Control CPU ratios are CPU seconds / wall seconds, normalized to one logical CPU.",
                               "partial attribution remains partial even if offline consistency passes."])
    (root / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recompute saved timeline accounting without Torch")
    parser.add_argument("run", type=Path)
    parser.add_argument("--pair", action="store_true", help="Check and compare an exact paired output directory")
    args = parser.parse_args()
    result = compare_pair(args.run) if args.pair else check_run(args.run)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if args.pair or result["passed"] else 1)
