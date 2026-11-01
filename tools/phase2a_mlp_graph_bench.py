#!/usr/bin/env python3
"""Phase 2A: single-layer MLP static-buffer HIP graph screening.

Question
--------
Before any 27-layer integration, decide with measurements whether

    static_in.copy_(x); hipGraphLaunch(replay)

is cheaper on the *host* than the real eager path

    fc_in (rocBLAS GEMM) -> custom GELU (Triton) -> fc_out (rocBLAS GEMM)

for one real ProGenMLP at decode shapes. The device math is unchanged; only
the host submission path and the replay/copy overhead differ.

Groups (one MLP call)
---------------------
G0 eager              y = mlp(x)                        3 kernel launches
G1 eager + copy       static_in.copy_(x); y = mlp(static_in)  3 launches + 1 D2D copy
G2 graph + copy       static_in.copy_(x); graph.replay()      1 graph launch + 1 D2D copy
G3 graph, no update   graph.replay()                    1 graph launch

Why G1 exists: the integration would have to copy ln_1's output (a fresh tensor
every layer) into a static buffer. G1 isolates that copy from the replay. G3
isolates the replay from the copy: if replay alone is not clearly cheaper than
three eager submissions, the whole idea cannot win and 27-layer work stops.

This is a local screening experiment, not a contest benchmark. It never runs a
full generation and never writes to the model execution path.

Evidence
--------
* host wall per call (no sync: submission rate), sync wall per call, device
  window per call;
* device activity time per call from torch.profiler (same kernels, so a graph
  must not increase them);
* observed host runtime API counts (hipLaunchKernel / hipGraphLaunch /
  memcpy) from key_averages, using the same exact-name sets as
  tools/profile_inference.py. A graph group that shows zero kernel-launch APIs
  while the replay writes its output is direct evidence that a replay happened
  instead of a silent eager fallback;
* ULP statistics for graph-vs-eager against the eager-vs-eager control, plus a
  per-operator determinism breakdown (fc_in / GELU / fc_out run in isolation);
* lifecycle checks: NaN sentinel overwritten, buffer pointers stable, device
  memory growth, A->B->A requests, interleaved eager/graph calls, eager path
  after capture.

Known implementation facts this script relies on (verified against the branch)
--------------------------------------------------------------------------------
* ProGenMLP.forward is fc_in -> act -> fc_out -> dropout; dropout p=0.0 in the
  checkpoint config, so it is the identity and contributes no kernel.
* FusedNewGELU requires inference mode (it raises when grad is enabled) and a
  contiguous FP32 CUDA/HIP input; fused_gelu allocates its output with
  torch.empty_like and launches one Triton kernel with enable_fp_fusion=False.
* torch.cuda.CUDAGraph, torch.cuda.graph, Triton and rocBLAS capture/replay
  were already proven on this device (docs/analysis/hip-graph-decode/PHASE0_1.md
  section 8). This script re-observes the runtime API counts on the branch.

Exit code: 0 when the experiment completed and result.json was written,
1 when the experiment itself failed, 2 when --check failed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "progen2") not in sys.path:
    sys.path.insert(0, str(ROOT / "progen2"))

# Exact runtime API names, copied from tools/profile_inference.py so the graph
# evidence uses the same definition as the repository's profiler summaries.
KERNEL_LAUNCH_APIS = frozenset({
    "hipLaunchKernel", "hipExtModuleLaunchKernel", "hipModuleLaunchKernel",
    "hipLaunchCooperativeKernel", "hipModuleLaunchCooperativeKernel",
    "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel",
})
GRAPH_LAUNCH_APIS = frozenset({"hipGraphLaunch", "cudaGraphLaunch"})
MEMCPY_APIS = frozenset({
    "hipMemcpy", "hipMemcpyAsync", "hipMemcpyHtoD", "hipMemcpyDtoH",
    "hipMemcpyDtoD", "hipMemcpy2D", "hipMemcpy2DAsync",
    "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2D", "cudaMemcpy2DAsync",
})

GROUPS = ("G0_eager", "G1_eager_copy", "G2_graph_copy", "G3_graph_no_update")

# Pre-registered gates. Keep in sync with
# docs/analysis/hip-graph-decode/PHASE2A_DESIGN.md section 6.
P1_B1_HOST_RATIO = 0.90      # G2 <= 0.90 * G0 host per call at B1
P2_B8_HOST_RATIO = 0.95      # G2 <= 0.95 * G0 host per call at B8
P3_REPLAY_RATIO = 0.60       # G3 <= 0.60 * G0 host per call at B1
P4_DEVICE_RATIO = 1.10       # report-only: G2/G0 device activity ratio (v2/v3)
P4_NET_B1_RATIO = 0.90       # v2+: G2 <= 0.90 * G0 sync wall at B1
P4_NET_B8_RATIO = 0.95       # v2+: G2 <= 0.95 * G0 sync wall at B8
P5_KERNEL_MAX_PER_CALL = 3   # v2+: graph replay must not reproduce the eager launch set
P5_G3_SYNC_B1_RATIO = 0.80   # v3: replay-only sync wall < 0.80 * eager at B1
P5_G3_SYNC_B8_RATIO = 0.90   # v3: replay-only sync wall < 0.90 * eager at B8
N2_REL_ERROR_FLOOR = 1e-5    # v2+: relative-error tolerance floor
N2_NEARZERO_ABS_FLOOR = 1e-6  # v3: near-zero absolute-error tolerance floor
P6_STABILITY_IQR_RATIO = 0.30
MEM_ALLOCATED_GROWTH_LIMIT = 1 << 20   # 1 MiB allocated growth after warmup
MEM_RESERVED_GROWTH_LIMIT = 1 << 24    # 16 MiB reserved growth after warmup


def _git(*args):
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def report_env(device):
    import contextlib
    import io

    import torch
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        torch.__config__.show()
    return {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else None,
        "cudagraph_class": hasattr(torch.cuda, "CUDAGraph"),
        "graph_context": hasattr(torch.cuda, "graph"),
        "torch_config": buffer.getvalue(),
    }


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _ordered_bits(bits):
    # Monotonic ordering of IEEE-754 bit patterns: negative numbers are
    # inverted, positives get the sign bit set. This is the standard ULP
    # distance mapping used for float comparison.
    return (~bits) & 0xFFFFFFFF if bits & 0x80000000 else bits | 0x80000000


def pure_ulp(a, b):
    """ULP distance between two Python floats, used by --check without torch."""
    ba, bb = _float_bits(a), _float_bits(b)
    if math.isnan(a) or math.isnan(b):
        return None
    return abs(_ordered_bits(ba) - _ordered_bits(bb))


def ulp_distance_tensor(got, expected):
    """Elementwise ULP distance between two float32 tensors."""
    import torch

    if got.shape != expected.shape:
        raise ValueError(f"shape mismatch: {tuple(got.shape)} vs {tuple(expected.shape)}")
    a = got.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    b = expected.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered_a = torch.where(a >= 0x80000000, (~a) & 0xFFFFFFFF, a | 0x80000000)
    ordered_b = torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)
    return (ordered_a - ordered_b).abs().to(torch.float64)


def torch_ulp_stats(got, expected):
    """ULP distance summary plus near-zero diagnostics.

    ``max_ulp`` alone is dominated by elements whose reference is close to
    zero (a 1e-38 difference is hundreds of thousands of ULPs). The extra
    fields report the reference magnitude at the worst element and the ULP
    distance over elements with |ref| >= 1e-3, so a near-zero artifact is
    visible instead of being mistaken for a numerical regression.
    """
    import torch

    distance = ulp_distance_tensor(got, expected)
    flat = distance.flatten()
    reference_abs = expected.detach().abs().flatten()
    worst = int(torch.argmax(flat).item())
    mask = reference_abs >= 1e-3
    filtered = flat[mask] if bool(mask.any()) else flat[:1]
    relative = ((got.float() - expected.float()).abs()
                / expected.float().abs().clamp_min(1e-12)).flatten()
    relative_filtered = relative[mask] if bool(mask.any()) else relative[:1]
    absdiff = (got.float() - expected.float()).abs().flatten()
    nearzero = ~mask
    nearzero_absdiff = absdiff[nearzero] if bool(nearzero.any()) else absdiff[:1]
    return {
        "max": float(flat.max().item()),
        "p50": float(torch.quantile(flat, 0.50).item()),
        "p99": float(torch.quantile(flat, 0.99).item()),
        "mean": float(flat.mean().item()),
        "fraction_gt_1": float((flat > 1).float().mean().item()),
        "elements": int(flat.numel()),
        "max_ulp_reference_abs": float(reference_abs[worst].item()),
        "max_abs_reference": float(reference_abs.max().item()),
        "fraction_reference_lt_1e-3": float((reference_abs < 1e-3).float().mean().item()),
        "nearzero_count": int(nearzero.sum().item()),
        "max_abs_diff_absref_lt_1e-3": float(nearzero_absdiff.max().item()),
        "max_ulp_absref_ge_1e-3": float(filtered.max().item()),
        "p99_ulp_absref_ge_1e-3": float(torch.quantile(filtered, 0.99).item()),
        "max_relative_error": float(relative.max().item()),
        "p99_relative_error": float(torch.quantile(relative, 0.99).item()),
        "max_relative_error_ge_1e-3": float(relative_filtered.max().item()),
        "p99_relative_error_ge_1e-3": float(torch.quantile(relative_filtered, 0.99).item()),
        "bitwise_equal": bool(torch.equal(got, expected)),
        "max_abs_diff": float(absdiff.max().item()),
    }


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def summarize_rounds(results, key):
    values = sorted(float(row[key]) for row in results)
    return {
        "median": statistics.median(values),
        "p25": _percentile(values, 0.25),
        "p75": _percentile(values, 0.75),
        "min": values[0],
        "max": values[-1],
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def count_runtime_apis(events):
    """Count observed host runtime APIs; same exact-name policy as profile_inference."""
    kernel, graph, memcpy = {}, {}, {}
    for event in events:
        if str(getattr(event, "device_type", "")).split(".")[-1].upper() != "CPU":
            continue
        name = event.key
        count = int(getattr(event, "count", 1))
        if name in KERNEL_LAUNCH_APIS:
            kernel[name] = kernel.get(name, 0) + count
        elif name in GRAPH_LAUNCH_APIS:
            graph[name] = graph.get(name, 0) + count
        elif name in MEMCPY_APIS:
            memcpy[name] = memcpy.get(name, 0) + count
    return {
        "kernel_launch_api_count": sum(kernel.values()),
        "kernel_launch_api_counts": dict(sorted(kernel.items())),
        "graph_launch_api_count": sum(graph.values()),
        "graph_launch_api_counts": dict(sorted(graph.items())),
        "memcpy_api_count": sum(memcpy.values()),
        "memcpy_api_counts": dict(sorted(memcpy.items())),
    }


def load_real_mlp(model_dir, device, layer_index=0):
    """Load the checkpoint, keep one real ProGenMLP, discard the rest."""
    import torch
    from mlp_fusion.gelu import FusedNewGELU
    from models.progen.modeling_progen import ProGenForCausalLM

    started = time.perf_counter()
    model = ProGenForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    load_s = time.perf_counter() - started
    config = model.config
    block = model.transformer.h[layer_index]
    mlp = block.mlp
    mlp.act = FusedNewGELU(mlp.act).eval()
    mlp.eval()
    mlp.to(device)
    weight = mlp.fc_in.weight.detach().clone()
    del model
    torch.cuda.empty_cache()
    return mlp, config, load_s, weight


def capture_graph(mlp, static_in, device, warmup=10, debug_dump=None):
    import torch

    def run():
        return mlp(static_in)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    debug_error = None
    if debug_dump and hasattr(graph, "enable_debug_mode"):
        try:
            graph.enable_debug_mode()
        except BaseException as exc:
            debug_error = f"enable_debug_mode: {type(exc).__name__}: {exc}"
    allocated_before = torch.cuda.memory_allocated(device)
    started = time.perf_counter()
    with torch.cuda.graph(graph):
        static_out = run()
    torch.cuda.synchronize(device)
    capture_s = time.perf_counter() - started
    allocated_after = torch.cuda.memory_allocated(device)
    if debug_dump and hasattr(graph, "debug_dump"):
        try:
            graph.debug_dump(str(debug_dump))
        except BaseException as exc:
            debug_error = f"{debug_error}; debug_dump: {type(exc).__name__}: {exc}" if debug_error else f"debug_dump: {type(exc).__name__}: {exc}"
    return {
        "graph": graph,
        "static_out": static_out,
        "capture_s": capture_s,
        "memory_allocated_before_capture": allocated_before,
        "memory_allocated_after_capture": allocated_after,
        "debug_error": debug_error,
    }


def time_group(call, n, device):
    import torch

    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    host_start = time.perf_counter()
    start_event.record()
    for _ in range(n):
        call()
    end_event.record()
    host_end = time.perf_counter()
    torch.cuda.synchronize(device)
    sync_end = time.perf_counter()
    # sync_us_per_call is a THROUGHPUT measure: host enqueues n calls back to
    # back and then waits once. It is NOT the latency of a single interleaved
    # call in a real generate() loop (which would interleave attention work and
    # per-layer submissions). Interpret accordingly.
    return {
        "host_us_per_call": (host_end - host_start) / n * 1e6,
        "event_us_per_call": start_event.elapsed_time(end_event) * 1e3 / n,
        "sync_us_per_call": (sync_end - host_start) / n * 1e6,
    }


def profiler_probe(call, n, device, iterations_expected):
    import torch
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        call()
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        torch.cuda.synchronize(device)
    events = prof.key_averages()
    counts = count_runtime_apis(events)
    native = prof.events()
    device_events = [event for event in native
                     if str(getattr(event, "device_type", "")).split(".")[-1].upper() in {"CUDA", "HIP"}]
    device_time_us = sum(event.time_range.elapsed_us() for event in device_events)
    kernel_events = [event for event in device_events
                     if "memcpy" not in event.key.lower() and "memset" not in event.key.lower()]
    kernel_time_us = sum(event.time_range.elapsed_us() for event in kernel_events)
    keyavg_kernel_us = sum(
        getattr(event, "self_device_time_total", 0.0) or 0.0
        for event in events
        if "memcpy" not in event.key.lower() and "memset" not in event.key.lower())
    return {
        **counts,
        "profiled_calls": n,
        "device_activity_count": len(device_events),
        "kernel_activity_count": len(kernel_events),
        "device_activity_us_total": device_time_us,
        "device_activity_us_per_call": device_time_us / n,
        "kernel_activity_us_total": kernel_time_us,
        "kernel_activity_us_per_call": kernel_time_us / n,
        "kernel_activity_us_per_call_keyavg": keyavg_kernel_us / n,
        "expected_kernel_launch_apis": iterations_expected,
        "observed_launch_apis_match": counts["kernel_launch_api_count"] == iterations_expected,
    }


def profiler_details(call, n, device, top=30):
    """Raw profiler evidence: exact names, counts and device time per activity.

    The compact gate only stores totals. This helper is for the diagnostic run:
    it shows whether graph replay is reported as ``hipGraphLaunch`` plus some
    ``hipLaunchKernel`` records (ROCm roctracer does this for graph nodes on
    some builds) and whether device activities are duplicated, which would
    otherwise be misread as a device-time regression.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        call()
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        torch.cuda.synchronize(device)

    rows = []
    for event in prof.key_averages():
        device_us = float(getattr(event, "self_device_time_total", 0.0) or 0.0)
        cpu_us = float(getattr(event, "self_cpu_time_total", 0.0) or 0.0)
        if device_us <= 0 and cpu_us <= 0:
            continue
        rows.append({"name": event.key, "count": int(event.count),
                     "self_cpu_us": cpu_us, "self_device_us": device_us})
    rows.sort(key=lambda row: row["self_device_us"], reverse=True)

    device_by_name = {}
    cpu_runtime = {}
    for event in prof.events():
        kind = str(getattr(event, "device_type", "")).split(".")[-1].upper()
        if kind in {"CUDA", "HIP"}:
            row = device_by_name.setdefault(event.key, {"name": event.key, "count": 0, "total_us": 0.0})
            row["count"] += 1
            row["total_us"] += event.time_range.elapsed_us()
        elif kind == "CPU" and ("hip" in event.key.lower() or "cuda" in event.key.lower()):
            cpu_runtime[event.key] = cpu_runtime.get(event.key, 0) + 1
    return {
        "profiled_calls": n,
        "key_averages_top": rows[:top],
        "device_by_name": sorted(device_by_name.values(), key=lambda row: row["total_us"], reverse=True),
        "cpu_runtime_by_name": dict(sorted(cpu_runtime.items())),
        "graph_launch_api_count": sum(count for name, count in cpu_runtime.items() if name in GRAPH_LAUNCH_APIS),
        "kernel_launch_api_count": sum(count for name, count in cpu_runtime.items() if name in KERNEL_LAUNCH_APIS),
    }


def _make_call(kind, mlp, graph, static_in, static_out, source):
    if kind == "G0_eager":
        return lambda: mlp(source)
    if kind == "G1_eager_copy":
        return lambda: mlp(static_in.copy_(source))
    if kind == "G2_graph_copy":
        def graph_copy():
            static_in.copy_(source)
            graph.replay()
        return graph_copy
    if kind == "G3_graph_no_update":
        return lambda: graph.replay()
    raise ValueError(kind)


def numerical_phase(mlp, graph, static_in, static_out, source, ref_runs=16, trials=8):
    """Per-input eager-vs-eager control against graph-vs-eager, plus per-operator."""
    import torch

    control_pool = []
    graph_pool = []
    per_trial = []
    trial_outputs = []
    graph_finite = True
    for trial in range(trials):
        source.copy_(torch.randn_like(source))
        static_in.copy_(source)
        with torch.inference_mode():
            reference = mlp(static_in).detach().clone()
            control = []
            for _ in range(ref_runs):
                candidate = mlp(static_in).detach().clone()
                control.append(torch_ulp_stats(candidate, reference))
            graph_rows = []
            last_got = None
            for _ in range(ref_runs):
                static_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                got = static_out.detach().clone()
                if not bool(torch.isfinite(got).all()):
                    graph_finite = False
                graph_rows.append(torch_ulp_stats(got, reference))
                last_got = got
            trial_outputs.append(last_got)
        control_pool.extend(control)
        graph_pool.extend(graph_rows)
        per_trial.append({
            "control_max_ulp": max(row["max"] for row in control),
            "graph_max_ulp": max(row["max"] for row in graph_rows),
        })

    # Different inputs must produce different outputs; only then the graph is
    # reading its input buffer rather than replaying a stale result.
    responds = True
    if len(trial_outputs) >= 2:
        first = trial_outputs[0]
        responds = any(not bool(torch.equal(first, other)) for other in trial_outputs[1:])

    def aggregate(rows):
        return {
            "max_ulp": max(row["max"] for row in rows),
            "p99_ulp_max": max(row["p99"] for row in rows),
            "mean_max": max(row["mean"] for row in rows),
            "fraction_gt_1_max": max(row["fraction_gt_1"] for row in rows),
            "max_ulp_absref_ge_1e-3": max(row["max_ulp_absref_ge_1e-3"] for row in rows),
            "p99_ulp_absref_ge_1e-3": max(row["p99_ulp_absref_ge_1e-3"] for row in rows),
            "max_abs_diff_absref_lt_1e-3": max(row["max_abs_diff_absref_lt_1e-3"] for row in rows),
            "max_relative_error": max(row["max_relative_error"] for row in rows),
            "p99_relative_error": max(row["p99_relative_error"] for row in rows),
            "max_relative_error_ge_1e-3": max(row["max_relative_error_ge_1e-3"] for row in rows),
            "p99_relative_error_ge_1e-3": max(row["p99_relative_error_ge_1e-3"] for row in rows),
            "worst_reference_abs_min": min(row["max_ulp_reference_abs"] for row in rows),
            "bitwise_all": all(row["bitwise_equal"] for row in rows),
            "runs": len(rows),
        }

    return {
        "control_ulp": aggregate(control_pool),
        "graph_ulp": aggregate(graph_pool),
        "per_trial": per_trial,
        "graph_finite": graph_finite,
        "responds_to_input": responds,
    }


def per_operator_phase(mlp, source, runs=16):
    """Isolate fc_in / GELU / fc_out determinism with the same input."""
    import torch

    with torch.inference_mode():
        source.copy_(torch.randn_like(source))
        fc_in_first = mlp.fc_in(source).detach().clone()
        gelu_first = mlp.act(fc_in_first).detach().clone()
        fc_out_first = mlp.fc_out(gelu_first).detach().clone()
        results = {}
        for name, first, call in (
            ("fc_in", fc_in_first, lambda: mlp.fc_in(source)),
            ("gelu", gelu_first, lambda: mlp.act(fc_in_first)),
            ("fc_out", fc_out_first, lambda: mlp.fc_out(gelu_first)),
        ):
            deterministic = True
            max_ulp = 0.0
            for _ in range(runs - 1):
                got = call().detach().clone()
                deterministic = deterministic and bool(torch.equal(got, first))
                max_ulp = max(max_ulp, torch_ulp_stats(got, first)["max"])
            results[name] = {"runs": runs, "bitwise_deterministic": deterministic, "max_ulp": max_ulp}
    return results


def lifecycle_phase(mlp, graph, static_in, static_out, device, replays=1000):
    import torch

    checks = {}
    with torch.inference_mode():
        source_a = torch.randn_like(static_in)
        source_b = torch.randn_like(static_in)
        ptr_in = static_in.data_ptr()
        ptr_out = static_out.data_ptr()

        static_in.copy_(source_a)
        static_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        checks["sentinel_overwritten"] = bool(torch.isfinite(static_out).all())

        reference_a = mlp(static_in).detach().clone()
        graph.replay()
        torch.cuda.synchronize(device)
        first_a = static_out.detach().clone()
        checks["graph_matches_eager_a"] = torch_ulp_stats(first_a, reference_a)

        static_in.copy_(source_b)
        graph.replay()
        torch.cuda.synchronize(device)
        out_b = static_out.detach().clone()
        checks["responds_to_different_input"] = not bool(torch.equal(out_b, first_a))

        static_in.copy_(source_a)
        graph.replay()
        torch.cuda.synchronize(device)
        second_a = static_out.detach().clone()
        checks["second_request_a_ulp"] = torch_ulp_stats(second_a, first_a)

        allocated_before = torch.cuda.memory_allocated(device)
        reserved_before = torch.cuda.memory_reserved(device)
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize(device)
        allocated_after = torch.cuda.memory_allocated(device)
        reserved_after = torch.cuda.memory_reserved(device)
        checks["memory"] = {
            "replays": replays,
            "allocated_growth_bytes": allocated_after - allocated_before,
            "reserved_growth_bytes": reserved_after - reserved_before,
        }

        finite = True
        interleave_rows = []
        for index in range(50):
            if index % 2 == 0:
                static_in.copy_(source_a)
                graph.replay()
                graph_out = static_out.detach().clone()
                finite = finite and bool(torch.isfinite(graph_out).all())
            else:
                eager_out = mlp(static_in).detach().clone()
                finite = finite and bool(torch.isfinite(eager_out).all())
                interleave_rows.append(torch_ulp_stats(graph_out, eager_out))
        checks["interleave"] = {
            "finite": finite,
            "n_pairs": len(interleave_rows),
            "max_ulp_filtered": max(row["max_ulp_absref_ge_1e-3"] for row in interleave_rows) if interleave_rows else None,
            "max_abs_diff_nearzero": max(row["max_abs_diff_absref_lt_1e-3"] for row in interleave_rows) if interleave_rows else None,
        }

        eager_after = mlp(static_in).detach().clone()
        checks["eager_after_capture"] = torch_ulp_stats(eager_after, reference_a)
        checks["pointers"] = {
            "static_in_before": ptr_in, "static_in_after": static_in.data_ptr(),
            "static_out_before": ptr_out, "static_out_after": static_out.data_ptr(),
            "stable": ptr_in == static_in.data_ptr() and ptr_out == static_out.data_ptr(),
        }
    return checks


def cross_shape_check(mlp, shape_objects, device, iters=10):
    """Alternate B1/B8 graph replays; each shape must keep matching its own eager.

    ``shape_objects`` maps shape_key -> {graph, static_in, static_out, source}.
    This replaces the previous static ``independent_graphs=True`` assertion with
    a real B1->B8->B1 interleaving observation.
    """
    import torch

    refs = {}
    rows = {shape: [] for shape in shape_objects}
    finite = {shape: True for shape in shape_objects}
    with torch.inference_mode():
        for shape, obj in shape_objects.items():
            obj["static_in"].copy_(obj["source"])
            refs[shape] = mlp(obj["static_in"]).detach().clone()
        for _ in range(iters):
            for shape, obj in shape_objects.items():
                obj["static_in"].copy_(obj["source"])
                obj["graph"].replay()
                torch.cuda.synchronize(device)
                got = obj["static_out"].detach().clone()
                finite[shape] = finite[shape] and bool(torch.isfinite(got).all())
                rows[shape].append(torch_ulp_stats(got, refs[shape]))
    return {
        shape: {
            "finite": finite[shape],
            "replays": len(rows[shape]),
            "max_ulp_filtered": max(row["max_ulp_absref_ge_1e-3"] for row in rows[shape]),
            "max_abs_diff_nearzero": max(row["max_abs_diff_absref_lt_1e-3"] for row in rows[shape]),
        }
        for shape in shape_objects
    }


def evaluate_gates(result):
    """Pre-registered decision rules, pure-python so --check can test them."""
    gates = {}
    reasons = {}

    def gate(name, passed, reason):
        gates[name] = bool(passed)
        if not passed:
            reasons[name] = reason

    summary = result.get("summary", {})
    profiler = result.get("profiler", {})
    shapes = ("B1", "B8")

    def host(shape, group):
        return summary.get(shape, {}).get(group, {}).get("host_us_median")

    def kernel_time(shape, group):
        return profiler.get(shape, {}).get(group, {}).get("kernel_activity_us_per_call")

    def scaled(value, factor):
        return None if value is None else value * factor

    def less_equal(left, right):
        return left is not None and right is not None and left <= right

    have_shapes = all(shape in summary and shape in profiler for shape in shapes)
    gate("P0_both_shapes", have_shapes, "B1 and B8 must both be measured")

    def sync(shape, group):
        return summary.get(shape, {}).get(group, {}).get("sync_us_median")

    if have_shapes:
        gate("P1_host_B1_graph_copy_le_90pct_eager",
             less_equal(host("B1", "G2_graph_copy"), scaled(host("B1", "G0_eager"), P1_B1_HOST_RATIO)),
             f"G2 host {host('B1', 'G2_graph_copy')} us vs 0.90*G0 {scaled(host('B1', 'G0_eager'), P1_B1_HOST_RATIO)} us")
        gate("P2_host_B8_graph_copy_le_95pct_eager",
             less_equal(host("B8", "G2_graph_copy"), scaled(host("B8", "G0_eager"), P2_B8_HOST_RATIO)),
             f"G2 host {host('B8', 'G2_graph_copy')} us vs 0.95*G0 {scaled(host('B8', 'G0_eager'), P2_B8_HOST_RATIO)} us")
        gate("P3_host_B1_replay_only_le_60pct_eager",
             less_equal(host("B1", "G3_graph_no_update"), scaled(host("B1", "G0_eager"), P3_REPLAY_RATIO)),
             f"G3 host {host('B1', 'G3_graph_no_update')} us vs 0.60*G0 {scaled(host('B1', 'G0_eager'), P3_REPLAY_RATIO)} us")

        # v2: net end-to-end latency (sync wall) is the objective; device-only
        # neutrality was replaced because replay has a fixed, measured overhead
        # (2 scalar int64 fills + input copy). The device ratio is still reported.
        gate("P4_net_latency_B1_graph_copy_le_90pct",
             less_equal(sync("B1", "G2_graph_copy"), scaled(sync("B1", "G0_eager"), P4_NET_B1_RATIO)),
             f"G2 sync {sync('B1', 'G2_graph_copy')} us vs 0.90*G0 {scaled(sync('B1', 'G0_eager'), P4_NET_B1_RATIO)} us")
        gate("P4_net_latency_B8_graph_copy_le_95pct",
             less_equal(sync("B8", "G2_graph_copy"), scaled(sync("B8", "G0_eager"), P4_NET_B8_RATIO)),
             f"G2 sync {sync('B8', 'G2_graph_copy')} us vs 0.95*G0 {scaled(sync('B8', 'G0_eager'), P4_NET_B8_RATIO)} us")

        device_ratios = {}
        for shape in shapes:
            dev_g2 = kernel_time(shape, "G2_graph_copy")
            dev_g0 = kernel_time(shape, "G0_eager")
            device_ratios[shape] = round(dev_g2 / dev_g0, 4) if (dev_g0 and dev_g2 is not None) else None
        result.setdefault("evidence", {})["device_activity_ratio_G2_over_G0"] = device_ratios

        runtime_modes = {}
        runtime_inconclusive = False
        for shape in shapes:
            row = profiler.get(shape, {}).get("G2_graph_copy", {})
            calls = row.get("profiled_calls")
            if not calls:
                runtime_modes[shape] = "missing"
                runtime_inconclusive = True
                continue
            graph_apis = row.get("graph_launch_api_count") or 0
            kernel_apis = row.get("kernel_launch_api_count") or 0
            g3_ratio = P5_G3_SYNC_B1_RATIO if shape == "B1" else P5_G3_SYNC_B8_RATIO
            replay_cheap = less_equal(sync(shape, "G3_graph_no_update"),
                                      scaled(sync(shape, "G0_eager"), g3_ratio))
            if graph_apis == calls and kernel_apis <= P5_KERNEL_MAX_PER_CALL * calls and replay_cheap:
                # Replay evidenced: graph launch count matches calls and no eager
                # launch set is reproduced.
                runtime_modes[shape] = "strict"
            elif graph_apis == 0 and kernel_apis <= P5_KERNEL_MAX_PER_CALL * calls and replay_cheap:
                # Critical graph API (hipGraphLaunch) not observed in the profiler:
                # this is INCONCLUSIVE, never a PASS and never a hard STOP by itself.
                runtime_modes[shape] = "inconclusive_api_unobserved"
                runtime_inconclusive = True
            else:
                # API count mismatch / kernel launch over cap / replay not cheaper
                # than eager: hard failure.
                runtime_modes[shape] = "bad"
        p5_pass = bool(runtime_modes) and all(mode == "strict" for mode in runtime_modes.values())
        gate("P5_graph_runtime_evidence", p5_pass,
             f"runtime evidence modes: {runtime_modes} (graph API unobserved => INCONCLUSIVE)")
        result.setdefault("evidence", {})["graph_runtime_modes"] = runtime_modes
        result.setdefault("evidence", {})["runtime_inconclusive"] = runtime_inconclusive

        stable = True
        for shape in shapes:
            for group in ("G0_eager", "G2_graph_copy"):
                row = summary.get(shape, {}).get(group, {})
                median = row.get("host_us_median")
                p25, p75 = row.get("host_us_p25"), row.get("host_us_p75")
                if not median or p25 is None or p75 is None:
                    stable = False
                    continue
                stable = stable and (p75 - p25) / median <= P6_STABILITY_IQR_RATIO
        gate("P6_host_measurement_stability", stable,
             "round-to-round host IQR/median > 0.30 for a decision group")

    numerical = result.get("numerical", {})
    numerical_ready = all(shape in numerical for shape in shapes)
    finite = numerical_ready and all(numerical[shape].get("graph_finite") is True for shape in shapes)
    gate("N1_graph_writes_finite_output", finite, "a replay left NaN in the output buffer")

    def envelope(shape):
        control = numerical.get(shape, {}).get("control_ulp", {})
        graph_ulp = numerical.get(shape, {}).get("graph_ulp", {})
        values = (
            graph_ulp.get("max_ulp_absref_ge_1e-3"), control.get("max_ulp_absref_ge_1e-3"),
            graph_ulp.get("p99_ulp_absref_ge_1e-3"), control.get("p99_ulp_absref_ge_1e-3"),
            graph_ulp.get("fraction_gt_1_max"), control.get("fraction_gt_1_max"),
            graph_ulp.get("max_relative_error_ge_1e-3"), control.get("max_relative_error_ge_1e-3"),
            graph_ulp.get("max_abs_diff_absref_lt_1e-3"), control.get("max_abs_diff_absref_lt_1e-3"),
        )
        if any(value is None for value in values):
            return False
        return (values[0] <= max(1.0, values[1])
                and values[2] <= max(1.0, values[3])
                and values[4] <= max(0.01, values[5] + 0.01)
                and values[6] <= max(N2_REL_ERROR_FLOOR, values[7])
                and values[8] <= max(N2_NEARZERO_ABS_FLOOR, values[9]))

    gate("N2_ulp_within_eager_control_envelope",
         numerical_ready and all(envelope(shape) for shape in shapes),
         "graph ULP/relative/near-zero-absolute distribution exceeds the eager-vs-eager control envelope")

    life = result.get("lifecycle", {})
    gate("L1_sentinel_overwritten", bool(life.get("sentinel_overwritten")), "sentinel NaN survived replay")
    gate("L2_pointers_stable", bool(life.get("pointers", {}).get("stable")), "static buffer pointer moved")

    memory = life.get("memory", {})
    allocated_growth = memory.get("allocated_growth_bytes")
    reserved_growth = memory.get("reserved_growth_bytes")
    gate("L3_memory_growth_bounded",
         allocated_growth is not None and reserved_growth is not None
         and allocated_growth <= MEM_ALLOCATED_GROWTH_LIMIT
         and reserved_growth <= MEM_RESERVED_GROWTH_LIMIT,
         f"allocated growth {allocated_growth} B, reserved growth {reserved_growth} B")

    b1_control = numerical.get("B1", {}).get("control_ulp", {})
    b1_control_max_ulp = b1_control.get("max_ulp_absref_ge_1e-3")
    b1_control_nearzero = b1_control.get("max_abs_diff_absref_lt_1e-3")

    def within_envelope(stats, ctrl_max, ctrl_nearzero):
        if not isinstance(stats, dict):
            return False
        filtered = stats.get("max_ulp_absref_ge_1e-3")
        nearzero = stats.get("max_abs_diff_absref_lt_1e-3")
        if filtered is None or ctrl_max is None:
            return False
        ok = filtered <= max(1.0, ctrl_max)
        if nearzero is not None and ctrl_nearzero is not None:
            ok = ok and nearzero <= max(N2_NEARZERO_ABS_FLOOR, ctrl_nearzero)
        return ok

    interleave = life.get("interleave", {})
    interleave_ok = bool(interleave.get("finite")) and within_envelope(
        {"max_ulp_absref_ge_1e-3": interleave.get("max_ulp_filtered"),
         "max_abs_diff_absref_lt_1e-3": interleave.get("max_abs_diff_nearzero")},
        b1_control_max_ulp, b1_control_nearzero)

    gate("L4_cross_request_and_interleave",
         bool(life.get("responds_to_different_input"))
         and interleave_ok
         and within_envelope(life.get("second_request_a_ulp"), b1_control_max_ulp, b1_control_nearzero),
         "A->B->A or interleaved eager/graph run exceeded the eager-vs-eager envelope")

    gate("L5_eager_after_capture_within_envelope",
         within_envelope(life.get("eager_after_capture"), b1_control_max_ulp, b1_control_nearzero),
         "eager path after capture exceeded the pre-capture eager envelope")

    cross = result.get("cross_shape", {})
    cross_ok = bool(cross) and all(
        isinstance(cross.get(shape), dict) and cross[shape].get("finite")
        and within_envelope(
            {"max_ulp_absref_ge_1e-3": cross[shape].get("max_ulp_filtered"),
             "max_abs_diff_absref_lt_1e-3": cross[shape].get("max_abs_diff_nearzero")},
            numerical.get(shape, {}).get("control_ulp", {}).get("max_ulp_absref_ge_1e-3"),
            numerical.get(shape, {}).get("control_ulp", {}).get("max_abs_diff_absref_lt_1e-3"))
        for shape in shapes)
    gate("L6_cross_shape_alternation", cross_ok, "B1/B8 graph alternation failed or missing")

    result["gates"] = gates
    result["gate_failures"] = reasons
    all_pass = all(gates.values())
    runtime_inconclusive = bool(result.get("evidence", {}).get("runtime_inconclusive", False))
    if all_pass:
        result["status"] = "passed"
        result["decision"] = "PROCEED_TO_27_LAYER"
    elif runtime_inconclusive and all(
            value for key, value in gates.items() if key != "P5_graph_runtime_evidence"):
        # Only the replay-evidence gate is inconclusive (critical graph API not
        # observable) and every other gate passed: INCONCLUSIVE, not a pass and
        # not a hard STOP.
        result["status"] = "inconclusive"
        result["decision"] = "INCONCLUSIVE"
    else:
        result["status"] = "failed"
        result["decision"] = "STOP"
    return gates


def torch_stub_isfinite(stats):
    # evaluate_gates runs without importing torch; the caller stores a numeric
    # summary, so a finite stats dict with a numeric max is enough here.
    return isinstance(stats, dict) and isinstance(stats.get("max"), (int, float)) and math.isfinite(stats["max"])


def run_experiment(args):
    import torch

    device = torch.device(args.device)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    result = {
        "purpose": "phase2a_mlp_graph_screening_not_benchmark",
        "schema": "phase2a-v3",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "git_status": _git("status", "--short", "--branch"),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "env": report_env(device),
        "status": "running",
        "stages": [],
    }

    def save():
        (output_root / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")

    def stage(name, **details):
        result["stages"].append({"name": name, "utc": datetime.now(timezone.utc).isoformat(), **details})
        save()
        print(f"[phase2a] {name}: {details}", flush=True)

    save()

    mlp, config, load_s, weight = load_real_mlp(Path(args.model_dir), device, args.layer)
    result["model"] = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "layer_index": args.layer,
        "load_s": load_s,
        "n_embd": config.n_embd,
        "n_inner": 4 * config.n_embd,
        "activation": config.activation_function,
        "resid_pdrop": config.resid_pdrop,
        "weight_sample_sha256": None,
        "fc_in_weight_shape": list(weight.shape),
    }
    import hashlib
    result["model"]["weight_sample_sha256"] = hashlib.sha256(weight.cpu().numpy().tobytes()).hexdigest()
    del weight
    stage("model_loaded", load_s=round(load_s, 3))

    result["timing"] = {}
    result["summary"] = {}
    result["profiler"] = {}
    result["capture"] = {}
    result["numerical"] = {}
    result["per_op"] = {}

    sources = {}
    shape_objects = {}
    with torch.inference_mode():
        for batch in args.batches:
            shape_key = f"B{batch}"
            source = torch.randn(batch, 1, config.n_embd, device=device, dtype=torch.float32)
            sources[shape_key] = source
            static_in = torch.empty_like(source)
            static_in.copy_(source)

            captured = capture_graph(mlp, static_in, device, warmup=args.warmup)
            graph = captured["graph"]
            static_out = captured["static_out"]
            shape_objects[shape_key] = {"graph": graph, "static_in": static_in,
                                        "static_out": static_out, "source": source}
            result["capture"][shape_key] = {
                "static_in_ptr": static_in.data_ptr(),
                "static_out_ptr": static_out.data_ptr(),
                "static_out_shape": list(static_out.shape),
                "capture_s": captured["capture_s"],
                "memory_allocated_before_capture": captured["memory_allocated_before_capture"],
                "memory_allocated_after_capture": captured["memory_allocated_after_capture"],
            }
            stage("captured", shape=shape_key, capture_s=round(captured["capture_s"], 4))

            result["numerical"][shape_key] = numerical_phase(
                mlp, graph, static_in, static_out, source,
                ref_runs=args.ulp_runs, trials=args.ulp_trials)
            result["per_op"][shape_key] = per_operator_phase(mlp, source, runs=args.op_runs)
            stage("numerical", shape=shape_key,
                  graph_max_ulp=result["numerical"][shape_key]["graph_ulp"]["max_ulp"],
                  control_max_ulp=result["numerical"][shape_key]["control_ulp"]["max_ulp"])

            calls = {}
            for group in GROUPS:
                calls[group] = _make_call(group, mlp, graph, static_in, static_out, source)

            rounds = {group: [] for group in GROUPS}
            for round_index in range(args.rounds):
                order = GROUPS if round_index % 2 == 0 else tuple(reversed(GROUPS))
                for group in order:
                    call = calls[group]
                    for _ in range(args.warmup):
                        call()
                    measured = time_group(call, args.iters, device)
                    measured["round"] = round_index
                    rounds[group].append(measured)

            result["timing"][shape_key] = {
                group: [
                    {"round": row["round"],
                     "host_us_per_call": row["host_us_per_call"],
                     "event_us_per_call": row["event_us_per_call"],
                     "sync_us_per_call": row["sync_us_per_call"]}
                    for row in rows
                ]
                for group, rows in rounds.items()
            }
            result["summary"][shape_key] = {
                group: {
                    "host_us_median": summarize_rounds(rows, "host_us_per_call")["median"],
                    "host_us_p25": summarize_rounds(rows, "host_us_per_call")["p25"],
                    "host_us_p75": summarize_rounds(rows, "host_us_per_call")["p75"],
                    "host_us_min": summarize_rounds(rows, "host_us_per_call")["min"],
                    "host_us_max": summarize_rounds(rows, "host_us_per_call")["max"],
                    "host_us_stdev": summarize_rounds(rows, "host_us_per_call")["stdev"],
                    "event_us_median": summarize_rounds(rows, "event_us_per_call")["median"],
                    "sync_us_median": summarize_rounds(rows, "sync_us_per_call")["median"],
                }
                for group, rows in rounds.items()
            }
            stage("timed", shape=shape_key)

            for group in GROUPS:
                call = calls[group]
                result["profiler"][shape_key] = result["profiler"].get(shape_key, {})
                result["profiler"][shape_key][group] = profiler_probe(
                    call, args.prof_iters, device, args.prof_iters * 3 if group.startswith("G0") or group.startswith("G1") else 0)
            stage("profiled", shape=shape_key)

            if shape_key == "B1" and args.lifecycle_replays:
                result["lifecycle"] = lifecycle_phase(mlp, graph, static_in, static_out, device,
                                                      replays=args.lifecycle_replays)
                stage("lifecycle", **{k: v for k, v in result["lifecycle"].items() if k in
                                      ("sentinel_overwritten", "responds_to_different_input")})

    # Cross-shape check: really alternate B1/B8 graph replays and compare each
    # shape's output to its own eager reference, instead of asserting
    # independence by construction.
    if len(shape_objects) > 1:
        result["cross_shape"] = cross_shape_check(mlp, shape_objects, device)

    evaluate_gates(result)
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()

    compact = {
        "purpose": result["purpose"],
        "git_commit": result["git_commit"],
        "git_branch": result["git_branch"],
        "env": {k: result["env"][k] for k in ("torch", "hip", "device_name")},
        "model": result["model"],
        "capture": result["capture"],
        "summary": result["summary"],
        "profiler": {
            shape: {
                group: {k: row.get(k) for k in (
                    "kernel_launch_api_count", "graph_launch_api_count", "memcpy_api_count",
                    "device_activity_count", "device_activity_us_per_call",
                    "kernel_activity_us_per_call", "profiled_calls")}
                for group, row in groups.items()
            }
            for shape, groups in result["profiler"].items()
        },
        "numerical": result["numerical"],
        "per_op": result["per_op"],
        "lifecycle": result.get("lifecycle", {}),
        "cross_shape": result.get("cross_shape", {}),
        "gates": result["gates"],
        "gate_failures": result["gate_failures"],
        "status": result["status"],
        "decision": result["decision"],
        "result_path": str(output_root / "result.json"),
    }
    print("BEGIN_PHASE2A_EVIDENCE", flush=True)
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)
    print("END_PHASE2A_EVIDENCE", flush=True)
    print(f"Saved Phase 2A result: {output_root / 'result.json'}", flush=True)
    return 0


def _frames(event, limit=14):
    stack = getattr(event, "stack", None) or []
    frames = []
    for frame in stack:
        if isinstance(frame, (list, tuple)) and len(frame) >= 3:
            frames.append(f"{frame[2]} ({frame[0]}:{frame[1]})")
        else:
            frames.append(str(frame))
    return frames[-limit:]


def _summarize_dot(path):
    import re

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    labels = re.findall(r'label="([^"]*)"', text)
    fill = [label for label in labels if "fill" in label.lower()]
    return {
        "dot_path": str(path),
        "node_count": len(labels),
        "fill_node_count": len(fill),
        "fill_nodes": fill[:20],
        "first_labels": labels[:30],
    }


def run_fill_trace(args):
    """Locate the extra fill kernels seen during graph replay, without debug mode.

    The ROCm ``CUDAGraph.debug_dump`` path releases the graph when the dump is
    written; replaying afterwards crashes in C++. It also produced an empty DOT
    file here. So this mode:
      1. monkeypatches ``Tensor.fill_`` to see whether the fill is issued from
         Python at all;
      2. profiles replay with ``record_shapes=True`` (no stack) to get the
         filled tensor's shape/dtype;
      3. only then attempts ``with_stack=True`` and prints what it can, so a
         hard crash in the stack path still leaves evidence 1 and 2 printed.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    device = torch.device(args.device)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    result = {
        "purpose": "phase2a_fill_origin_trace_not_benchmark",
        "git_commit": _git("rev-parse", "HEAD"),
        "env": report_env(device),
        "python_fill_calls": [],
        "fill_events_record_shapes": [],
        "cpu_ops_seen": [],
        "stack_events": [],
        "stack_error": None,
    }
    mlp, config, load_s, weight = load_real_mlp(Path(args.model_dir), device, args.layer)
    del weight
    batch = args.batches[0]
    source = torch.randn(batch, 1, config.n_embd, device=device, dtype=torch.float32)
    static_in = torch.empty_like(source)
    static_in.copy_(source)

    with torch.inference_mode():
        captured = capture_graph(mlp, static_in, device, warmup=args.warmup)
        graph = captured["graph"]

        original_fill = torch.Tensor.fill_

        def traced_fill(self, *fill_args, **fill_kwargs):
            result["python_fill_calls"].append(
                {"shape": list(self.shape), "dtype": str(self.dtype)})
            return original_fill(self, *fill_args, **fill_kwargs)

        result["python_patch_ok"] = False
        try:
            torch.Tensor.fill_ = traced_fill
            result["python_patch_ok"] = True
        except BaseException as exc:
            result["python_patch_error"] = f"{type(exc).__name__}: {exc}"
        try:
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize(device)
        finally:
            if result["python_patch_ok"]:
                torch.Tensor.fill_ = original_fill

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize(device)
        for event in prof.events():
            if "fill" in event.key.lower():
                result["fill_events_record_shapes"].append({
                    "key": event.key,
                    "input_shapes": [str(shape) for shape in (getattr(event, "input_shapes", None) or [])],
                    "duration_us": float(event.time_range.elapsed_us()),
                    "count": int(getattr(event, "count", 1)),
                })
        result["cpu_ops_seen"] = sorted({
            event.key for event in prof.events()
            if str(getattr(event, "device_type", "")).endswith("CPU") and event.key.startswith("aten::")})

        # Print the safe evidence before attempting the stack path, which may
        # abort the process inside ROCm tracing.
        print("BEGIN_PHASE2A_FILL_BASIC", flush=True)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        print("END_PHASE2A_FILL_BASIC", flush=True)

        print("BEGIN_PHASE2A_FILL_STACK_ATTEMPT", flush=True)
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         with_stack=True, record_shapes=True) as stacked:
                for _ in range(2):
                    graph.replay()
                torch.cuda.synchronize(device)
            for event in stacked.events():
                if "fill" in event.key.lower():
                    result["stack_events"].append({
                        "key": event.key,
                        "input_shapes": [str(shape) for shape in (getattr(event, "input_shapes", None) or [])],
                        "stack": _frames(event),
                    })
        except BaseException as exc:
            result["stack_error"] = f"{type(exc).__name__}: {exc}"
        print("BEGIN_PHASE2A_FILL_STACK", flush=True)
        print(json.dumps({"stack_events": result["stack_events"],
                          "stack_error": result["stack_error"]}, ensure_ascii=False, indent=2), flush=True)
        print("END_PHASE2A_FILL_STACK", flush=True)

    (output_root / "fill_trace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(f"Saved fill trace: {output_root / 'fill_trace.json'}", flush=True)
    return 0


def run_diagnose(args):
    """Print exact profiler names/counts and near-zero-aware ULP evidence.

    No timing gates and no decision: this run exists only to explain the pilot
    failures (P4/P5 runtime-record semantics, N2 near-zero ULP) before the v2
    decision run.
    """
    import torch

    device = torch.device(args.device)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    diag = {
        "purpose": "phase2a_diagnostic_not_benchmark",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "env": report_env(device),
        "groups": {},
        "ulp": {},
    }
    mlp, config, load_s, weight = load_real_mlp(Path(args.model_dir), device, args.layer)
    diag["model"] = {"load_s": load_s, "n_embd": config.n_embd}
    del weight

    batch = args.batches[0]
    source = torch.randn(batch, 1, config.n_embd, device=device, dtype=torch.float32)
    static_in = torch.empty_like(source)
    static_in.copy_(source)
    with torch.inference_mode():
        captured = capture_graph(mlp, static_in, device, warmup=args.warmup)
        graph, static_out = captured["graph"], captured["static_out"]
        diag["capture_s"] = captured["capture_s"]
        calls = {group: _make_call(group, mlp, graph, static_in, static_out, source) for group in GROUPS}
        for group in GROUPS:
            diag["groups"][group] = profiler_details(calls[group], args.prof_iters, device)
        diag["copy_only"] = profiler_details(lambda: static_in.copy_(source), args.prof_iters, device)

        source.copy_(torch.randn_like(source))
        static_in.copy_(source)
        reference = mlp(static_in).detach().clone()
        control = [torch_ulp_stats(mlp(static_in).detach().clone(), reference) for _ in range(16)]
        graph_rows = []
        for _ in range(16):
            static_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            graph_rows.append(torch_ulp_stats(static_out.detach().clone(), reference))

    keys = ("max", "p99", "max_ulp_reference_abs", "max_ulp_absref_ge_1e-3",
            "p99_ulp_absref_ge_1e-3", "max_relative_error", "p99_relative_error",
            "fraction_reference_lt_1e-3", "bitwise_equal")

    def slim(rows):
        return [{key: row[key] for key in keys} for row in rows]

    def aggregate(rows):
        return {
            "runs": len(rows),
            "max_max": max(row["max"] for row in rows),
            "max_p99": max(row["p99"] for row in rows),
            "max_ulp_reference_abs_at_worst": min(row["max_ulp_reference_abs"] for row in rows),
            "max_ulp_absref_ge_1e-3": max(row["max_ulp_absref_ge_1e-3"] for row in rows),
            "p99_ulp_absref_ge_1e-3": max(row["p99_ulp_absref_ge_1e-3"] for row in rows),
            "max_relative_error": max(row["max_relative_error"] for row in rows),
            "p99_relative_error": max(row["p99_relative_error"] for row in rows),
            "fraction_reference_lt_1e-3": max(row["fraction_reference_lt_1e-3"] for row in rows),
            "bitwise_all": all(row["bitwise_equal"] for row in rows),
        }

    diag["ulp"] = {"control": slim(control), "graph": slim(graph_rows)}
    compact = {
        "purpose": diag["purpose"],
        "git_commit": diag["git_commit"],
        "env": {key: diag["env"][key] for key in ("torch", "hip", "device_name")},
        "model": diag["model"],
        "capture_s": diag["capture_s"],
        "groups": {
            group: {
                "profiled_calls": details["profiled_calls"],
                "graph_launch_api_count": details["graph_launch_api_count"],
                "kernel_launch_api_count": details["kernel_launch_api_count"],
                "cpu_runtime_by_name": details["cpu_runtime_by_name"],
                "device_by_name": details["device_by_name"],
                "key_averages_top": details["key_averages_top"][:15],
            }
            for group, details in diag["groups"].items()
        },
        "copy_only": {
            "cpu_runtime_by_name": diag["copy_only"]["cpu_runtime_by_name"],
            "device_by_name": diag["copy_only"]["device_by_name"],
        },
        "ulp": {
            "control": aggregate(control),
            "graph": aggregate(graph_rows),
        },
        "ul_detail": {
            "worst_graph_reference_abs": sorted(row["max_ulp_reference_abs"] for row in graph_rows),
            "graph_max_ulp": sorted(row["max"] for row in graph_rows),
        },
    }
    diag["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (output_root / "diagnose.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print("BEGIN_PHASE2A_DIAG", flush=True)
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)
    print("END_PHASE2A_DIAG", flush=True)
    print(f"Saved diagnostic: {output_root / 'diagnose.json'}", flush=True)
    return 0


def _synthetic_result():
    return {
        "summary": {
            "B1": {
                "G0_eager": {"host_us_median": 10.0, "host_us_p25": 9.0, "host_us_p75": 10.0, "sync_us_median": 10.0},
                "G1_eager_copy": {"host_us_median": 11.0, "host_us_p25": 10.0, "host_us_p75": 11.0, "sync_us_median": 11.0},
                "G2_graph_copy": {"host_us_median": 8.0, "host_us_p25": 7.5, "host_us_p75": 8.5, "sync_us_median": 8.0},
                "G3_graph_no_update": {"host_us_median": 5.0, "host_us_p25": 4.5, "host_us_p75": 5.5, "sync_us_median": 5.0},
            },
            "B8": {
                "G0_eager": {"host_us_median": 12.0, "host_us_p25": 11.0, "host_us_p75": 12.0, "sync_us_median": 12.0},
                "G1_eager_copy": {"host_us_median": 13.0, "host_us_p25": 12.0, "host_us_p75": 13.0, "sync_us_median": 13.0},
                "G2_graph_copy": {"host_us_median": 11.0, "host_us_p25": 10.5, "host_us_p75": 11.5, "sync_us_median": 11.0},
                "G3_graph_no_update": {"host_us_median": 7.0, "host_us_p25": 6.5, "host_us_p75": 7.5, "sync_us_median": 7.0},
            },
        },
        "profiler": {
            shape: {
                group: {"profiled_calls": 20, "graph_launch_api_count": 20 if group.startswith("G2") or group.startswith("G3") else 0,
                        "kernel_launch_api_count": 0 if group.startswith("G2") or group.startswith("G3") else 60,
                        "device_activity_count": 60, "device_activity_us_per_call": 15.0,
                        "kernel_activity_us_per_call": 15.0}
                for group in GROUPS
            }
            for shape in ("B1", "B8")
        },
        "numerical": {
            shape: {"graph_finite": True,
                    "control_ulp": {"max_ulp_absref_ge_1e-3": 1.0, "p99_ulp_absref_ge_1e-3": 1.0,
                                    "fraction_gt_1_max": 0.0, "max_relative_error_ge_1e-3": 1e-6,
                                    "max_abs_diff_absref_lt_1e-3": 1e-7},
                    "graph_ulp": {"max_ulp_absref_ge_1e-3": 1.0, "p99_ulp_absref_ge_1e-3": 1.0,
                                  "fraction_gt_1_max": 0.0, "max_relative_error_ge_1e-3": 1e-6,
                                  "max_abs_diff_absref_lt_1e-3": 1e-7}}
            for shape in ("B1", "B8")
        },
        "lifecycle": {
            "sentinel_overwritten": True,
            "responds_to_different_input": True,
            "second_request_a_ulp": {"max_ulp_absref_ge_1e-3": 1.0, "max_abs_diff_absref_lt_1e-3": 1e-7},
            "interleave": {"finite": True, "max_ulp_filtered": 1.0, "max_abs_diff_nearzero": 1e-7},
            "eager_after_capture": {"max_ulp_absref_ge_1e-3": 1.0, "max_abs_diff_absref_lt_1e-3": 1e-7},
            "pointers": {"stable": True},
            "memory": {"allocated_growth_bytes": 0, "reserved_growth_bytes": 0},
        },
        "cross_shape": {
            shape: {"finite": True, "max_ulp_filtered": 1.0, "max_abs_diff_nearzero": 1e-7}
            for shape in ("B1", "B8")
        },
    }


def run_check():
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    def status_of(res):
        evaluate_gates(res)
        return res["status"], res["decision"], res.get("gate_failures", {})

    # ULP definition
    check("ulp_equal", pure_ulp(1.0, 1.0) == 0)
    next_float = struct.unpack("<f", struct.pack("<I", _float_bits(1.0) + 1))[0]
    check("ulp_one_step", pure_ulp(1.0, next_float) == 1)
    check("ulp_negative_vs_positive", pure_ulp(-1.0, 1.0) > 10**9)
    check("ulp_nan_none", pure_ulp(float("nan"), 1.0) is None)

    # baseline passes
    status, decision, _ = status_of(_synthetic_result())
    check("gates_pass_synthetic", status == "passed" and decision == "PROCEED_TO_27_LAYER")

    # P1 host threshold boundary: exactly 0.90 -> pass; just above -> fail
    res = _synthetic_result()
    res["summary"]["B1"]["G2_graph_copy"]["host_us_median"] = 9.0  # == 0.90*10
    check("P1_boundary_pass", status_of(res)[0] == "passed")
    res = _synthetic_result()
    res["summary"]["B1"]["G2_graph_copy"]["host_us_median"] = 9.0001
    check("P1_boundary_fail", status_of(res)[0] == "failed")

    # P4 net-latency boundary (B8 sync): 0.95*12 = 11.4 (float-safe ±0.01)
    res = _synthetic_result()
    res["summary"]["B8"]["G2_graph_copy"]["sync_us_median"] = 11.39
    check("P4_B8_boundary_pass", status_of(res)[0] == "passed")
    res = _synthetic_result()
    res["summary"]["B8"]["G2_graph_copy"]["sync_us_median"] = 11.41
    check("P4_B8_boundary_fail", status_of(res)[0] == "failed")

    # P5 asymmetric: B1 G3 sync > 0.80*10; B8 G3 sync within 0.90*12
    res = _synthetic_result()
    res["summary"]["B1"]["G3_graph_no_update"]["sync_us_median"] = 8.01
    check("P5_B1_replay_ratio_fail", status_of(res)[0] == "failed")
    res = _synthetic_result()
    res["summary"]["B1"]["G3_graph_no_update"]["sync_us_median"] = 5.0
    res["summary"]["B8"]["G3_graph_no_update"]["sync_us_median"] = 10.8  # == 0.90*12
    check("P5_B8_replay_ratio_0p90_pass", status_of(res)[0] == "passed")
    res = _synthetic_result()
    res["summary"]["B8"]["G3_graph_no_update"]["sync_us_median"] = 10.81
    check("P5_B8_replay_ratio_fail", status_of(res)[0] == "failed")

    # P5 kernel_launch above cap
    res = _synthetic_result()
    res["profiler"]["B1"]["G2_graph_copy"]["kernel_launch_api_count"] = 61  # > 3*20
    check("P5_kernel_launch_cap_fail", status_of(res)[0] == "failed")

    # P5: critical graph API unobservable (graph_launch == 0) => INCONCLUSIVE
    res = _synthetic_result()
    res["profiler"]["B1"]["G2_graph_copy"]["graph_launch_api_count"] = 0
    res["profiler"]["B8"]["G2_graph_copy"]["graph_launch_api_count"] = 0
    status, decision, _ = status_of(res)
    check("P5_graph_api_unobserved_inconclusive",
          status == "inconclusive" and decision == "INCONCLUSIVE")

    # P5: graph API count mismatch (0 < graph_launch != calls) => FAIL
    res = _synthetic_result()
    res["profiler"]["B1"]["G2_graph_copy"]["graph_launch_api_count"] = 5  # != 20 calls
    check("P5_graph_api_count_mismatch_fail", status_of(res)[0] == "failed")

    # P5: partial profiler missing (no profiled_calls) => INCONCLUSIVE
    res = _synthetic_result()
    del res["profiler"]["B8"]["G2_graph_copy"]["profiled_calls"]
    status, decision, _ = status_of(res)
    check("P5_missing_profiler_inconclusive",
          status == "inconclusive" and decision == "INCONCLUSIVE")

    # non-finite host time must FAIL (never PASS, never crash)
    res = _synthetic_result()
    res["summary"]["B1"]["G2_graph_copy"]["host_us_median"] = float("nan")
    check("NaN_host_time_fail", status_of(res)[0] == "failed")

    # zero median must FAIL P6 via the zero-guard (no ZeroDivisionError)
    res = _synthetic_result()
    res["summary"]["B1"]["G2_graph_copy"]["host_us_median"] = 0.0
    res["summary"]["B1"]["G2_graph_copy"]["host_us_p25"] = 0.0
    res["summary"]["B1"]["G2_graph_copy"]["host_us_p75"] = 0.0
    check("zero_median_p6_fail", status_of(res)[0] == "failed")

    # missing field: P4 sync missing -> no crash, failed
    res = _synthetic_result()
    del res["summary"]["B1"]["G0_eager"]["sync_us_median"]
    check("missing_sync_field_fail", status_of(res)[0] == "failed")

    # non-finite output
    res = _synthetic_result()
    res["numerical"]["B1"]["graph_finite"] = False
    check("N1_nonfinite_fail", status_of(res)[0] == "failed")

    # N2 near-zero absolute error exceeds control
    res = _synthetic_result()
    res["numerical"]["B1"]["graph_ulp"]["max_abs_diff_absref_lt_1e-3"] = 2e-6  # > max(1e-6, 1e-7)
    check("N2_nearzero_abs_fail", status_of(res)[0] == "failed")

    # L3 reserved growth above limit
    res = _synthetic_result()
    res["lifecycle"]["memory"]["reserved_growth_bytes"] = (1 << 24) + 1
    check("L3_reserved_growth_fail", status_of(res)[0] == "failed")
    # L3 release allowed (negative growth passes)
    res = _synthetic_result()
    res["lifecycle"]["memory"]["allocated_growth_bytes"] = -1000
    res["lifecycle"]["memory"]["reserved_growth_bytes"] = -1000
    check("L3_release_allowed_pass", status_of(res)[0] == "passed")

    # L4 interleave non-finite
    res = _synthetic_result()
    res["lifecycle"]["interleave"]["finite"] = False
    check("L4_interleave_nonfinite_fail", status_of(res)[0] == "failed")
    # L4 interleave envelope exceeded
    res = _synthetic_result()
    res["lifecycle"]["interleave"]["max_ulp_filtered"] = 5.0
    check("L4_interleave_envelope_fail", status_of(res)[0] == "failed")

    # L5 eager-after-capture envelope exceeded
    res = _synthetic_result()
    res["lifecycle"]["eager_after_capture"]["max_ulp_absref_ge_1e-3"] = 5.0
    check("L5_eager_after_envelope_fail", status_of(res)[0] == "failed")

    # L6 cross-shape missing / envelope exceeded
    res = _synthetic_result()
    res.pop("cross_shape")
    check("L6_cross_shape_missing_fail", status_of(res)[0] == "failed")
    res = _synthetic_result()
    res["cross_shape"]["B8"]["max_ulp_filtered"] = 5.0
    check("L6_cross_shape_envelope_fail", status_of(res)[0] == "failed")

    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(json.dumps({"status": "passed" if not failed else "failed", "failed": failed}))
    return 0 if not failed else 2


def print_plan():
    plan = {
        "groups": {
            "G0_eager": {"per_call_kernel_launches": "measured 4 (B1) / 6 (B8)", "per_call_memcpy": "2 (B1) / 0 (B8)", "per_call_graph_launch": 0},
            "G1_eager_copy": {"per_call_kernel_launches": "same as G0", "per_call_memcpy": "+1", "per_call_graph_launch": 0},
            "G2_graph_copy": {"per_call_graph_launch": 1, "per_call_extra_fill_kernel_launches": 2, "per_call_memcpy": 1,
                               "kernel_nodes_inside_graph": "4 MLP kernels"},
            "G3_graph_no_update": {"per_call_graph_launch": 1, "per_call_extra_fill_kernel_launches": 2, "per_call_memcpy": 0,
                                   "kernel_nodes_inside_graph": "4 MLP kernels"},
        },
        "measured_27_layers_per_token": {
            "eager_B1": {"kernel_launch_apis": 108, "memcpy_apis": 54, "host_apis": 162},
            "eager_B8": {"kernel_launch_apis": 162, "memcpy_apis": 0, "host_apis": 162},
            "graph_with_copy": {"graph_launch_apis": 27, "fill_kernel_launches": 54, "memcpy_apis": 27, "host_apis": 108},
            "note": "replay has 2 fixed int64-fill kernel launches per call (torch CUDAGraph internals); counts are measured, not the v1 model",
        },
        "gates": {
            "P1": "B1: G2 host <= 0.90 x G0 host",
            "P2": "B8: G2 host <= 0.95 x G0 host",
            "P3": "B1: G3 host <= 0.60 x G0 host",
            "P4": "net sync wall: B1 G2 <= 0.90 G0, B8 <= 0.95 G0 (device ratio reported, not gated)",
            "P5": "strict: graph_launch==calls and kernel_launch<=3/call and G3 sync <0.80 G0(B1)/<0.90 G0(B8); graph API unobserved => INCONCLUSIVE; count mismatch/over-cap/not-cheap => FAIL",
            "P6": "host IQR/median <= 0.30 for G0/G2",
            "N1": "replay overwrites NaN sentinel",
            "N2": "|ref|>=1e-3 ULP max/p99 <= max(1,control); fraction>1 <= control+0.01; rel err <= max(1e-5,control); near-zero abs err <= max(1e-6,control)",
            "L1": "sentinel overwritten",
            "L2": "static buffer pointers stable",
            "L3": "allocated growth <=1MiB and reserved growth <=16MiB (release allowed)",
            "L4": "A->B->A and interleaved eager/graph within eager envelope",
            "L5": "eager after capture within pre-capture eager envelope",
            "L6": "B1/B8 graph alternation real replay within envelope",
        },
    }
    print(json.dumps(plan, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-dir", default=str(ROOT / "progen2" / "checkpoints" / "progen2-medium"))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--output-root", default=str(ROOT / "data" / "hip-graph-phase2a"))
    parser.add_argument("--batches", default="1,8", help="comma-separated batch sizes (decode shape B x 1)")
    parser.add_argument("--iters", type=int, default=200, help="timed calls per round per group")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=20, help="untimed calls before each measured round")
    parser.add_argument("--prof-iters", type=int, default=20)
    parser.add_argument("--ulp-runs", type=int, default=16)
    parser.add_argument("--ulp-trials", type=int, default=8)
    parser.add_argument("--op-runs", type=int, default=16)
    parser.add_argument("--lifecycle-replays", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--check", action="store_true", help="run pure-python self-tests and exit")
    parser.add_argument("--print-plan", action="store_true", help="print call-count plan and exit")
    parser.add_argument("--diagnose", action="store_true",
                        help="print exact profiler names/counts and near-zero-aware ULP; no timing/gates")
    parser.add_argument("--fill-trace", action="store_true",
                        help="locate the extra fill kernels in graph replay (stack + graph DOT dump)")
    args = parser.parse_args()

    if args.check:
        return run_check()
    if args.print_plan:
        return print_plan()

    import torch
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.batches = [int(value) for value in args.batches.split(",") if value.strip()]
    if not args.batches or any(batch <= 0 for batch in args.batches):
        parser.error("--batches must be positive integers")
    try:
        if args.fill_trace:
            return run_fill_trace(args)
        if args.diagnose:
            return run_diagnose(args)
        return run_experiment(args)
    except BaseException as exc:
        result = {
            "purpose": "phase2a_mlp_graph_screening_not_benchmark",
            "schema": "phase2a-v1",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        output_root = Path(args.output_root).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
