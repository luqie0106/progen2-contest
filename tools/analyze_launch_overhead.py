#!/usr/bin/env python3
"""Offline host-launch/device-overlap evidence; never estimates causal speedup."""
from collections import Counter, defaultdict
from bisect import bisect_right
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from cpu_token_budget import SYNC_APIS
from profile_inference import KERNEL_LAUNCH_APIS
from timeline_report import contains

BUCKETS = ("launch_api", "sync_or_blocking_copy_api", "other_runtime", "aten_scope", "unmarked")


def analyze(trace):
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and "ts" in e and "dur" in e]
    roots = [e for e in events if e.get("cat") == "user_annotation"
             and e["name"] in ("timeline.generate", "contest_generate")]
    if len(roots) != 1:
        raise ValueError("Require exactly one explicit generation scope")
    root = roots[0]
    left, right = root["ts"], root["ts"] + root["dur"]
    phases = [e for e in events if e.get("cat") == "user_annotation"
              and e["name"].startswith("timeline.forward.") and contains(root, e)]
    runtime = [e for e in events if e.get("cat") in ("cuda_runtime", "hip_runtime")
               and e["pid"] == root["pid"] and left <= e["ts"]
               and e["ts"] + e["dur"] <= right + .01]
    launches = [e for e in runtime if e["name"] in KERNEL_LAUNCH_APIS]
    by_correlation, by_external = defaultdict(list), defaultdict(list)
    for e in runtime:
        if e.get("args", {}).get("correlation") is not None:
            by_correlation[e["args"]["correlation"]].append(e)
    for e in events:
        if e.get("cat") == "cpu_op" and e.get("args", {}).get("External id") is not None:
            by_external[e["args"]["External id"]].append(e)
    devices, identities = [], set()
    duplicate_records, missing_identity = 0, 0
    for e in events:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        if e["ts"] >= right or e["ts"] + e["dur"] <= left:
            continue
        args = e.get("args", {})
        identified = all(args.get(k) is not None for k in ("device", "stream", "correlation"))
        identity = (e["cat"], args.get("device"), args.get("stream"), args.get("correlation"), e["ts"], e["dur"], e["name"])
        if identified and identity in identities:
            duplicate_records += 1
            continue
        if identified:
            identities.add(identity)
        else:
            missing_identity += 1
        devices.append(e)
    device_ids = {e.get("args", {}).get("device") for e in devices}
    if not devices or len(device_ids) != 1 or None in device_ids:
        raise ValueError("Require captured activities on one explicit device")
    kernels_by_launch = defaultdict(list)
    links = Counter()
    for e in devices:
        if e["cat"] != "kernel":
            continue
        matches = by_correlation.get(e.get("args", {}).get("correlation"), [])
        if len(matches) != 1:
            links["missing" if not matches else "ambiguous"] += 1
        elif matches[0]["name"] not in KERNEL_LAUNCH_APIS:
            links["non_launch_runtime"] += 1
        else:
            links["unique_launch"] += 1
            kernels_by_launch[id(matches[0])].append(e)

    # Priority partitions synchronous main-thread scopes. Device activity is
    # an independent axis: CPU API time may overlap device work.
    boundaries = defaultdict(lambda: [0] * 5)
    boundaries[left]
    boundaries[right]
    ordered_phases = sorted(phases, key=lambda e: e["ts"])
    if any(a["ts"] + a["dur"] > b["ts"] for a, b in zip(ordered_phases, ordered_phases[1:])):
        raise ValueError("Overlapping explicit forward scopes")
    phase_starts = [e["ts"] for e in ordered_phases]
    for e in ordered_phases:
        boundaries[e["ts"]]
        boundaries[e["ts"] + e["dur"]]

    def phase_at(position):
        if not ordered_phases:
            return "unmarked"
        index = bisect_right(phase_starts, position) - 1
        if index >= 0 and position < ordered_phases[index]["ts"] + ordered_phases[index]["dur"]:
            return "prefill" if ordered_phases[index]["name"].endswith("prefill") else "decode"
        return "outside_forward"

    def add(e, index):
        a, b = max(left, e["ts"]), min(right, e["ts"] + e["dur"])
        if b > a:
            boundaries[a][index] += 1
            boundaries[b][index] -= 1

    for e in events:
        if e["pid"] != root["pid"] or e["tid"] != root["tid"]:
            continue
        if e.get("cat") in ("cuda_runtime", "hip_runtime"):
            index = 0 if e["name"] in KERNEL_LAUNCH_APIS else 1 if e["name"] in SYNC_APIS else 2
            add(e, index)
        elif e.get("cat") == "cpu_op" and e["name"].startswith("aten::"):
            add(e, 3)
    for e in devices:
        add(e, 4)
    active = [0] * 5
    previous = left
    totals, idle = Counter(), Counter()
    phase_totals = defaultdict(Counter)
    phase_idle = defaultdict(Counter)
    for position, delta in sorted(boundaries.items()):
        if position > previous:
            bucket = next((i for i in range(4) if active[i]), 4)
            elapsed = position - previous
            totals[BUCKETS[bucket]] += elapsed
            phase = phase_at(previous)
            phase_totals[phase][BUCKETS[bucket]] += elapsed
            if not active[4]:
                idle[BUCKETS[bucket]] += elapsed
                phase_idle[phase][BUCKETS[bucket]] += elapsed
        active = [a + b for a, b in zip(active, delta)]
        previous = position
    if not math.isclose(sum(totals.values()), right-left, rel_tol=1e-12, abs_tol=1e-6):
        raise ValueError("Main-thread wall partition did not balance")

    rows = []
    grouped = defaultdict(lambda: dict(calls=0, api_wall_sum_us=0., linked_kernels=0, kernel_duration_sum_us=0.))
    for e in sorted(launches, key=lambda e: e["ts"]):
        owners = [p for p in phases if contains(p, e)]
        if len(owners) > 1:
            raise ValueError("Overlapping explicit forward scopes")
        phase = ("other_cpu_thread" if e["tid"] != root["tid"] else
                 ("prefill" if owners[0]["name"].endswith("prefill") else "decode") if owners else
                 "outside_forward" if phases else "unmarked")
        candidates = by_external.get(e.get("args", {}).get("External id"), [])
        operator = candidates[0]["name"] if len(candidates) == 1 and contains(candidates[0], e) else "unresolved"
        kernels = kernels_by_launch.get(id(e), [])
        row = dict(phase=phase, api=e["name"], operator=operator, correlation=e.get("args", {}).get("correlation"),
                   start_us=e["ts"], api_wall_us=e["dur"], linked_kernels=len(kernels),
                   kernel_duration_sum_us=sum(k["dur"] for k in kernels))
        rows.append(row)
        group = grouped[phase, e["name"], operator]
        group["calls"] += 1
        group["api_wall_sum_us"] += e["dur"]
        group["linked_kernels"] += len(kernels)
        group["kernel_duration_sum_us"] += row["kernel_duration_sum_us"]
    main = [e for e in launches if e["tid"] == root["tid"]]
    main.sort(key=lambda e: e["ts"])
    gaps = [b["ts"] - a["ts"] - a["dur"] for a, b in zip(main, main[1:])]
    idle_sum = sum(idle.values())
    return dict(window_us=right-left, device_busy_union_us=(right-left)-idle_sum,
                no_device_activity_us=idle_sum,
                main_thread_wall_by_scope_us={k: totals[k] for k in BUCKETS},
                no_device_activity_by_main_thread_scope_us={k: idle[k] for k in BUCKETS},
                idle_inside_launch_share=idle["launch_api"] / idle_sum if idle_sum else None,
                explicit_cpu_phase_windows={p: dict(window_us=sum(v.values()),
                    main_thread_wall_by_scope_us={k: v[k] for k in BUCKETS},
                    no_device_activity_by_main_thread_scope_us={k: phase_idle[p][k] for k in BUCKETS})
                    for p, v in phase_totals.items()},
                host_launch_api_count=len(launches), main_thread_launch_api_count=len(main),
                launch_api_status="observed" if launches else "not_observed",
                operator_link_counts=dict(resolved=sum(r["operator"] != "unresolved" for r in rows),
                                          unresolved=sum(r["operator"] == "unresolved" for r in rows)),
                main_thread_api_wall_sum_us=sum(e["dur"] for e in main),
                interlaunch_gap_median_us=statistics.median(gaps) if gaps else None,
                overlapping_main_thread_launch_pairs=sum(x < 0 for x in gaps),
                kernel_links=dict(links), duplicate_device_records_excluded=duplicate_records,
                device_records_missing_identity=missing_identity,
                phase_labels_available=bool(phases),
                grouped_launches=[dict(phase=p, api=a, operator=o, **values)
                                  for (p, a, o), values in sorted(grouped.items())],
                limitations=["All durations are instrumented scope wall, not consumed CPU time or normal inference latency.",
                    "Idle is absence of captured kernel/copy/memset activity, not hardware utilization.",
                    "API/device overlap is not a critical-path analysis or causal speedup estimate.",
                    "ATen scope excludes runtime by priority; it is not pure Dispatcher. Unmarked is not Python.",
                    "Kernel links require unique runtime correlation. Operator labels require unique External id and CPU scope containment.",
                    "Kernel durations are cumulative activity time, separate from device union wall time.",
                    "Traces without explicit forward markers retain unmarked phases; no phase is guessed."]), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; original trace is never modified")
    args = parser.parse_args()
    summary, rows = analyze(json.loads(args.trace.read_text()))
    summary["trace"] = str(args.trace.resolve())
    summary["trace_sha256"] = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    summary["analysis_tool_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "launches.csv").open("w") as stream:
        fields = ("phase", "api", "operator", "correlation", "start_us", "api_wall_us", "linked_kernels", "kernel_duration_sum_us")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    from run_storage import set_run_permissions
    set_run_permissions(args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "grouped_launches"}, indent=2))


if __name__ == "__main__":
    main()
