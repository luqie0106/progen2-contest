#!/usr/bin/env python3
"""Independent re-computation of Phase 2A v3 result.json.

Purpose (Phase F of the audit):
    Recompute every gate from the RAW timing rounds and the stored numerical /
    lifecycle / cross-shape / profiler payloads, NOT from the script's own
    ``summary`` / ``gates`` / ``decision`` fields. Then diff the independent
    result against the script's self-reported judgment.

This script is deliberately standalone: it does NOT import
tools/phase2a_mlp_graph_bench.py, does not need torch, and does not need git.
It only reads result.json.

Usage:
    python VALIDATE_phase2a_v3.py <result.json> [--verbose]

Exit code:
    0  independent recompute finished and MATCHED the script's decision
    1  independent recompute finished but MISMATCHED the script's decision
    2  usage / file error

The auditor owns this file; it is not part of the experiment script.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

# ---- frozen thresholds (must equal tools/phase2a_mlp_graph_bench.py) ----
P1_B1_HOST_RATIO = 0.90
P2_B8_HOST_RATIO = 0.95
P3_REPLAY_RATIO = 0.60
P4_NET_B1_RATIO = 0.90
P4_NET_B8_RATIO = 0.95
P5_KERNEL_MAX_PER_CALL = 3
P5_G3_SYNC_B1_RATIO = 0.80
P5_G3_SYNC_B8_RATIO = 0.90
N2_REL_ERROR_FLOOR = 1e-5
N2_NEARZERO_ABS_FLOOR = 1e-6
P6_STABILITY_IQR_RATIO = 0.30
MEM_ALLOCATED_GROWTH_LIMIT = 1 << 20
MEM_RESERVED_GROWTH_LIMIT = 1 << 24

SHAPES = ("B1", "B8")
GROUPS = ("G0_eager", "G1_eager_copy", "G2_graph_copy", "G3_graph_no_update")


def pct(sorted_values, fraction):
    """Linear-interpolation percentile (same formula as the bench script)."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = fraction * (len(sorted_values) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def recompute_timing(result):
    """Recompute median/p25/p75 from raw timing rounds; return a summary dict."""
    timing = result.get("timing", {})
    out = {}
    for shape in SHAPES:
        out[shape] = {}
        for group in GROUPS:
            rows = timing.get(shape, {}).get(group)
            if not isinstance(rows, list) or not rows:
                out[shape][group] = None
                continue
            host = sorted(float(r["host_us_per_call"]) for r in rows)
            event = sorted(float(r["event_us_per_call"]) for r in rows)
            sync = sorted(float(r["sync_us_per_call"]) for r in rows)
            out[shape][group] = {
                "host_us_median": statistics.median(host),
                "host_us_p25": pct(host, 0.25),
                "host_us_p75": pct(host, 0.75),
                "host_us_min": host[0],
                "host_us_max": host[-1],
                "host_us_stdev": statistics.stdev(host) if len(host) > 1 else 0.0,
                "event_us_median": statistics.median(event),
                "sync_us_median": statistics.median(sync),
                "n_rounds": len(rows),
                "raw_host": host,
            }
    return out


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


def evaluate(result, summary):
    gates = {}
    reasons = {}

    def gate(name, ok, reason=None):
        gates[name] = bool(ok)
        if not ok:
            reasons[name] = reason

    profiler = result.get("profiler", {})
    numerical = result.get("numerical", {})
    life = result.get("lifecycle", {})
    cross = result.get("cross_shape", {})
    device_ratios = {}
    runtime_modes = {}
    runtime_inconclusive = False

    have = all(s in summary and s in profiler for s in SHAPES)
    gate("P0_both_shapes", have, "B1 and B8 must both be measured")

    def host(s, g):
        v = summary.get(s, {}).get(g)
        return None if v is None else v.get("host_us_median")

    def sync(s, g):
        v = summary.get(s, {}).get(g)
        return None if v is None else v.get("sync_us_median")

    def kernel_time(s, g):
        v = profiler.get(s, {}).get(g)
        return None if v is None else v.get("kernel_activity_us_per_call")

    def le(a, b):
        return a is not None and b is not None and a <= b

    if have:
        gate("P1_host_B1_graph_copy_le_90pct_eager",
             le(host("B1", "G2_graph_copy"), host("B1", "G0_eager") * P1_B1_HOST_RATIO))
        gate("P2_host_B8_graph_copy_le_95pct_eager",
             le(host("B8", "G2_graph_copy"), host("B8", "G0_eager") * P2_B8_HOST_RATIO))
        gate("P3_host_B1_replay_only_le_60pct_eager",
             le(host("B1", "G3_graph_no_update"), host("B1", "G0_eager") * P3_REPLAY_RATIO))
        gate("P4_net_latency_B1_graph_copy_le_90pct",
             le(sync("B1", "G2_graph_copy"), sync("B1", "G0_eager") * P4_NET_B1_RATIO))
        gate("P4_net_latency_B8_graph_copy_le_95pct",
             le(sync("B8", "G2_graph_copy"), sync("B8", "G0_eager") * P4_NET_B8_RATIO))

        device_ratios = {}
        for s in SHAPES:
            g2 = kernel_time(s, "G2_graph_copy")
            g0 = kernel_time(s, "G0_eager")
            device_ratios[s] = round(g2 / g0, 4) if (g0 and g2 is not None) else None

        for s in SHAPES:
            row = profiler.get(s, {}).get("G2_graph_copy", {})
            calls = row.get("profiled_calls")
            if not calls:
                runtime_modes[s] = "missing"
                runtime_inconclusive = True
                continue
            ga = row.get("graph_launch_api_count") or 0
            ka = row.get("kernel_launch_api_count") or 0
            ratio = P5_G3_SYNC_B1_RATIO if s == "B1" else P5_G3_SYNC_B8_RATIO
            cheap = le(sync(s, "G3_graph_no_update"), sync(s, "G0_eager") * ratio)
            if ga == calls and ka <= P5_KERNEL_MAX_PER_CALL * calls and cheap:
                runtime_modes[s] = "strict"
            elif ga == 0 and ka <= P5_KERNEL_MAX_PER_CALL * calls and cheap:
                runtime_modes[s] = "inconclusive_api_unobserved"
                runtime_inconclusive = True
            else:
                runtime_modes[s] = "bad"
        p5_pass = bool(runtime_modes) and all(mode == "strict" for mode in runtime_modes.values())
        gate("P5_graph_runtime_evidence", p5_pass, str(runtime_modes))

        stable = True
        for s in SHAPES:
            for g in ("G0_eager", "G2_graph_copy"):
                v = summary.get(s, {}).get(g)
                if not v:
                    stable = False
                    continue
                median = v.get("host_us_median")
                p25, p75 = v.get("host_us_p25"), v.get("host_us_p75")
                if not median or p25 is None or p75 is None:
                    stable = False
                    continue
                stable = stable and ((p75 - p25) / median) <= P6_STABILITY_IQR_RATIO
        gate("P6_host_measurement_stability", stable)

    # numerical
    num_ready = all(s in numerical for s in SHAPES)
    finite = num_ready and all(numerical[s].get("graph_finite") is True for s in SHAPES)
    gate("N1_graph_writes_finite_output", finite)

    def envelope(s):
        control = numerical.get(s, {}).get("control_ulp", {})
        graph_ulp = numerical.get(s, {}).get("graph_ulp", {})
        vals = (graph_ulp.get("max_ulp_absref_ge_1e-3"), control.get("max_ulp_absref_ge_1e-3"),
                graph_ulp.get("p99_ulp_absref_ge_1e-3"), control.get("p99_ulp_absref_ge_1e-3"),
                graph_ulp.get("fraction_gt_1_max"), control.get("fraction_gt_1_max"),
                graph_ulp.get("max_relative_error_ge_1e-3"), control.get("max_relative_error_ge_1e-3"),
                graph_ulp.get("max_abs_diff_absref_lt_1e-3"), control.get("max_abs_diff_absref_lt_1e-3"))
        if any(v is None for v in vals):
            return False
        return (vals[0] <= max(1.0, vals[1]) and vals[2] <= max(1.0, vals[3])
                and vals[4] <= max(0.01, vals[5] + 0.01)
                and vals[6] <= max(N2_REL_ERROR_FLOOR, vals[7])
                and vals[8] <= max(N2_NEARZERO_ABS_FLOOR, vals[9]))

    gate("N2_ulp_within_eager_control_envelope",
         num_ready and all(envelope(s) for s in SHAPES))

    # lifecycle
    gate("L1_sentinel_overwritten", bool(life.get("sentinel_overwritten")))
    gate("L2_pointers_stable", bool(life.get("pointers", {}).get("stable")))

    mem = life.get("memory", {})
    ag = mem.get("allocated_growth_bytes")
    rg = mem.get("reserved_growth_bytes")
    gate("L3_memory_growth_bounded",
         ag is not None and rg is not None
         and ag <= MEM_ALLOCATED_GROWTH_LIMIT and rg <= MEM_RESERVED_GROWTH_LIMIT)

    b1c = numerical.get("B1", {}).get("control_ulp", {})
    c_max = b1c.get("max_ulp_absref_ge_1e-3")
    c_nz = b1c.get("max_abs_diff_absref_lt_1e-3")

    il = life.get("interleave", {})
    il_ok = bool(il.get("finite")) and within_envelope(
        {"max_ulp_absref_ge_1e-3": il.get("max_ulp_filtered"),
         "max_abs_diff_absref_lt_1e-3": il.get("max_abs_diff_nearzero")}, c_max, c_nz)
    gate("L4_cross_request_and_interleave",
         bool(life.get("responds_to_different_input")) and il_ok
         and within_envelope(life.get("second_request_a_ulp"), c_max, c_nz))

    gate("L5_eager_after_capture_within_envelope",
         within_envelope(life.get("eager_after_capture"), c_max, c_nz))

    cross_ok = bool(cross) and all(
        isinstance(cross.get(s), dict) and cross[s].get("finite")
        and within_envelope(
            {"max_ulp_absref_ge_1e-3": cross[s].get("max_ulp_filtered"),
             "max_abs_diff_absref_lt_1e-3": cross[s].get("max_abs_diff_nearzero")},
            numerical.get(s, {}).get("control_ulp", {}).get("max_ulp_absref_ge_1e-3"),
            numerical.get(s, {}).get("control_ulp", {}).get("max_abs_diff_absref_lt_1e-3"))
        for s in SHAPES)
    gate("L6_cross_shape_alternation", cross_ok)

    return gates, reasons, device_ratios, runtime_modes, runtime_inconclusive


def compare_numbers(result, summary):
    """Diff independent summary against the script's stored summary."""
    diffs = []
    stored = result.get("summary", {})
    for s in SHAPES:
        for g in GROUPS:
            a = summary.get(s, {}).get(g)
            b = stored.get(s, {}).get(g)
            if a is None or not isinstance(b, dict):
                continue
            for k in ("host_us_median", "host_us_p25", "host_us_p75", "sync_us_median", "event_us_median"):
                av, bv = a.get(k), b.get(k)
                if av is None or bv is None:
                    diffs.append((s, g, k, "missing", av, bv))
                    continue
                if not math.isclose(av, bv, rel_tol=1e-9, abs_tol=1e-9):
                    diffs.append((s, g, k, "mismatch", av, bv))
    return diffs


def main():
    if len(sys.argv) < 2:
        print("usage: python VALIDATE_phase2a_v3.py <result.json> [--verbose]", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    verbose = "--verbose" in sys.argv[2:]
    result = json.loads(path.read_text(encoding="utf-8"))

    summary = recompute_timing(result)
    gates, reasons, device_ratios, runtime_modes, runtime_inconclusive = evaluate(result, summary)
    diffs = compare_numbers(result, summary)

    stored_gates = result.get("gates", {})
    stored_decision = result.get("decision")
    script_status = result.get("status")

    gate_diff = {k: (gates.get(k), stored_gates.get(k)) for k in sorted(set(gates) | set(stored_gates))}
    gate_mismatch = {k: v for k, v in gate_diff.items() if v[0] != v[1]}
    all_pass = all(gates.values())
    if all_pass:
        independent_decision = "PROCEED_TO_27_LAYER"
    elif runtime_inconclusive and all(
            v for k, v in gates.items() if k != "P5_graph_runtime_evidence"):
        independent_decision = "INCONCLUSIVE"
    else:
        independent_decision = "STOP"
    decision_match = independent_decision == stored_decision

    report = {
        "result_path": str(path),
        "schema": result.get("schema"),
        "git_commit": result.get("git_commit"),
        "recomputed_summary": {
            s: {g: {k: v for k, v in (summary.get(s, {}).get(g) or {}).items() if k != "raw_host"}
                for g in GROUPS}
            for s in SHAPES
        },
        "device_activity_ratio_G2_over_G0": device_ratios,
        "graph_runtime_modes": runtime_modes,
        "independent_gates": gates,
        "gate_failures": reasons,
        "independent_decision": independent_decision,
        "script_status": script_status,
        "script_decision": stored_decision,
        "decision_match": decision_match,
        "gate_mismatches": gate_mismatch,
        "summary_numeric_diffs": [list(d) for d in diffs],
    }

    print(json.dumps(report, indent=2))

    print("\n==== INDEPENDENT RECOMPUTE SUMMARY ====")
    print(f"independent_decision = {independent_decision}")
    print(f"script_decision      = {stored_decision}")
    print(f"decision_match       = {decision_match}")
    print(f"gate_mismatches      = {len(gate_mismatch)}")
    print(f"summary_diffs        = {len(diffs)}")
    for k, v in gate_mismatch.items():
        print(f"  GATE MISMATCH {k}: independent={v[0]} script={v[1]}")
    for d in diffs:
        print(f"  NUM DIFF {d[0]}/{d[1]}.{d[2]}: {d[3]} independent={d[4]} script={d[5]}")

    if verbose:
        print("\n==== PER-GATE ====")
        for k in sorted(gates):
            print(f"  {k}: independent={gates[k]} script={stored_gates.get(k)}")

    if decision_match and not gate_mismatch and not diffs:
        print("\nVALIDATOR_MATCH")
        return 0
    print("\nVALIDATOR_MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
