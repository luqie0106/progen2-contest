"""Exclusive per-token CPU scope wall budgets, explicitly not native CPU-time attribution."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import hashlib

SYNC_APIS = {"hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize",
             "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize",
             "hipMemcpyWithStream", "cudaMemcpy", "hipMemcpy"}
BUCKETS = ("sync_or_blocking_copy_scope_wall_us", "hip_runtime_excluding_sync_scope_wall_us",
           "aten_native_excluding_runtime_scope_wall_us", "unattributed_scope_wall_us")


def analyze_trace(trace):
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and "ts" in e and "dur" in e]
    roots = [e for e in events if e.get("cat") == "user_annotation" and e["name"] == "timeline.generate"]
    if len(roots) != 1:
        raise ValueError("Expected one timeline.generate scope")
    root = roots[0]
    left, right = root["ts"], root["ts"] + root["dur"]
    scopes = sorted([e for e in events if e.get("cat") == "user_annotation"
                     and e["name"].startswith("timeline.forward.")
                     and e["pid"] == root["pid"] and e["tid"] == root["tid"]], key=lambda e: e["ts"])
    if not scopes or scopes[0]["name"] != "timeline.forward.prefill":
        raise ValueError("Missing explicit Prefill/Decode scopes")
    expected_names = ["timeline.forward.prefill"] + [f"timeline.forward.decode.{i:04d}" for i in range(1, len(scopes))]
    if [scope["name"] for scope in scopes] != expected_names:
        raise ValueError("Unexpected Prefill/Decode step order")
    endpoints = defaultdict(lambda: [0, 0, 0])
    endpoints[left]
    endpoints[right]
    for event in events:
        if event.get("pid") != root["pid"] or event.get("tid") != root["tid"]:
            continue
        category, name = event.get("cat"), event["name"]
        if category in ("cuda_runtime", "hip_runtime"):
            bucket = 0 if name in SYNC_APIS else 1
        elif category == "cpu_op" and name.startswith("aten::"):
            bucket = 2
        else:
            continue
        a, b = max(left, event["ts"]), min(right, event["ts"] + event["dur"])
        if b > a:
            endpoints[a][bucket] += 1
            endpoints[b][bucket] -= 1
    active = [0, 0, 0]
    previous = left
    segments = []
    for position, delta in sorted(endpoints.items()):
        if position > previous:
            bucket = next((index for index, count in enumerate(active) if count > 0), 3)
            segments.append((previous, position, bucket))
        active = [count + change for count, change in zip(active, delta)]
        previous = position

    def budget(a, b):
        values = {name: math.fsum(max(0, min(end, b) - max(start, a))
                                  for start, end, index in segments if BUCKETS[index] == name)
                  for name in BUCKETS}
        values["observed_wall_us"] = b - a
        if not math.isclose(math.fsum(values[name] for name in BUCKETS), b-a, abs_tol=1e-6):
            raise ValueError("CPU scope wall partition failed")
        return values

    rows = []
    for index, scope in enumerate(scopes):
        end = scopes[index+1]["ts"] if index+1 < len(scopes) else right
        if not left <= scope["ts"] <= scope["ts"] + scope["dur"] <= end + .01:
            raise ValueError("Invalid/overlapping forward scopes")
        rows.append(dict(generated_step=index, phase="prefill" if index == 0 else "decode",
                         includes_request_tail=index == len(scopes)-1,
                         forward_wall_us=scope["dur"], post_forward_wall_us=end-scope["ts"]-scope["dur"],
                         **budget(scope["ts"], end)))

    def average(selected):
        if not selected:
            return None
        return dict(steps=len(selected), **{name: math.fsum(row[name] for row in selected) / len(selected)
                                           for name in (*BUCKETS, "observed_wall_us")})

    return dict(purpose="CPU_scope_wall_partition_not_four_way_CPU_busy_time", tokens=rows,
                request_preparation=budget(left, scopes[0]["ts"]),
                request_tail_after_last_forward=budget(scopes[-1]["ts"] + scopes[-1]["dur"], right),
                averages=dict(prefill_first_token=average(rows[:1]), decode_including_final_tail=average(rows[1:]),
                              decode_excluding_final_token=average(rows[1:-1])),
                unavailable_actual_cpu_times=dict(python_cpu_us=None, aten_dispatcher_cpu_us=None,
                                                 hip_runtime_cpu_us=None, synchronization_wait_cpu_us=None),
                limitations=["Buckets are exclusive wall intervals on the main thread, not consumed CPU time.",
                    "ATen minus runtime includes native wrappers/allocator/TensorIterator, not just Dispatcher.",
                    "Unattributed includes Python, framework/native code without markers, descheduling and profiler overhead; do not label it Python.",
                    "Sync/blocking-copy wall includes useful work and busy/blocking waits; actual waiting is unknown.",
                    "Step i starts at its forward and ends at the next forward; final step includes output conversion/final sync.",
                    "request_tail is already included in the final step; do not add it twice."])


def process_run(run, metadata=None):
    meta = metadata if metadata is not None else json.loads((run / "metadata.json").read_text())
    if metadata is None and meta["status"] != "completed":
        raise ValueError(f"Incomplete capture: {run}")
    result = analyze_trace(json.loads((run / "timeline.trace.json").read_text()))
    if len(result["tokens"]) != meta["profile_tokens"]:
        raise ValueError("Token count differs from capture metadata")
    result["source"] = meta["source"]
    result["analysis_schema_version"] = 1
    result["analysis_tool_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["actual_unprofiled_main_thread_cpu_us_per_generated_step"] = (
        statistics.median(row["main_thread_cpu_s"] for row in meta["controls"]) * 1e6 / meta["profile_tokens"])
    result["sampled_forward_main_thread_cpu_us_per_step"] = {
        phase: values["main_thread_cpu_s"] * 1e6 / values["forwards"]
        for phase, values in meta["sampled_phase_cpu_times"].items()}
    result["unprofiled_main_thread_non_running_wall_us_per_step"] = (
        statistics.median(max(0, row["wall_s"] - row["main_thread_cpu_s"]) for row in meta["controls"])
        * 1e6 / meta["profile_tokens"])
    result["limitations"].append("Wall minus main-thread CPU includes descheduling/blocked time; it excludes busy-spin waits and is not synchronization attribution.")
    (run / "cpu-token-budget.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pair", action="store_true")
    args = parser.parse_args()
    runs = [path.parent for path in args.run.glob("*/*/*/metadata.json")] if args.pair else [args.run]
    if not runs:
        parser.error("No metadata in exact output directory")
    for run in sorted(runs):
        result = process_run(run)
        print(json.dumps(dict(run=str(run), averages=result["averages"],
                              actual_unprofiled_main_thread_cpu_us_per_generated_step=
                              result["actual_unprofiled_main_thread_cpu_us_per_generated_step"]), indent=2))
