#!/usr/bin/env python3
"""Offline attribution of GPU copies to their launching ATen operator.

Answers "what does this copy copy?" with evidence, never with kernel names:
every device activity is followed correlation -> cuda_runtime -> cpu_op, and the
category (kernel / gpu_memcpy / gpu_memset), the direction (HtoD / DtoH / DtoD /
unknown) and the evidence grade are reported per event.

Hard rules enforced here:

* One archive per run. Rows carry the archive SHA-256 and the trace SHA-256, and
  the script refuses to merge two archives into one statistic.
* Each row keeps correlation id, External id, timestamp, duration, direction and
  an evidence grade, so any aggregate can be traced back to raw events.
* Shape and stride are reported only when the trace actually stored them. When
  ``Input Dims`` is missing the field is ``Unknown``; shapes are never derived
  from source code.
* A zero count only ever means "no direct link in this capture". The conclusion
  text is generated with that scope, never generalised.

Evidence grades:

    A   one runtime event, one containing ATen op, category recorded in the trace
    B   correlation resolved but the containing ATen op is absent or ambiguous
    C   no runtime event for this correlation (the link itself is unavailable)

Usage:
    python tools/attribute_copies.py <archive.tar.gz> --output <dir>
"""
import argparse
import collections
import csv
import hashlib
import json
import statistics
import sys
import tarfile
from pathlib import Path

DEVICE_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
DIRECTION_TOKENS = (("DtoD", "DtoD"), ("HtoD", "HtoD"), ("DtoH", "DtoH"))


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def direction_of(runtime_name, event):
    """Direction only from what the trace records: event name, then runtime name.

    torch writes the direction into the gpu_memcpy event name
    ("Memcpy HtoD (Pageable -> Device)"); the runtime API name alone is often
    just "hipMemcpyAsync" and carries no direction.
    """
    args = event.get("args") or {}
    for key in ("direction", "Direction", "copy_type"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    for text in (event.get("name") or "", runtime_name or ""):
        for token, label in DIRECTION_TOKENS:
            if token in text:
                return label
        lowered = text.lower()
        if "host -> device" in lowered or "pageable -> device" in lowered \
                or "pinned -> device" in lowered:
            return "HtoD"
        if "device -> host" in lowered:
            return "DtoH"
        if "device -> device" in lowered:
            return "DtoD"
    combined = f"{event.get('name') or ''} {runtime_name or ''}"
    if "Memset" in combined:
        return "memset"
    return "unknown"


def shapes_of(event):
    """Return the recorded shapes, or None. Never infer from source.

    ``torch.profiler`` with ``record_shapes=True`` stores ``Input Dims`` on the
    CPU operator (``cpu_op``), not on the device kernel. This helper therefore
    works on whichever event carries the field.
    """
    args = event.get("args") or {}
    dims = args.get("Input Dims")
    if dims is None:
        return None
    return json.dumps(dims, ensure_ascii=False)


def build_index(events):
    runtime = {}
    for event in events:
        if event.get("cat") == "cuda_runtime" and event.get("ph") == "X":
            correlation = (event.get("args") or {}).get("correlation")
            if correlation is not None:
                runtime.setdefault(correlation, []).append(event)
    cpu = collections.defaultdict(list)
    for event in events:
        if event.get("cat") == "cpu_op" and event.get("ph") == "X":
            external = (event.get("args") or {}).get("External id")
            if external is not None:
                cpu[external].append(event)
    return runtime, cpu


def containing_ops(runtime_event, cpu):
    external = (runtime_event.get("args") or {}).get("External id")
    candidates = cpu.get(external, [])
    start = runtime_event["ts"]
    end = start + runtime_event.get("dur", 0)
    return [op for op in candidates
            if op.get("pid") == runtime_event.get("pid")
            and op.get("tid") == runtime_event.get("tid")
            and op["ts"] <= start
            and op["ts"] + op.get("dur", 0) >= end]


MODULE_PREFIX = "module::"


def build_module_scopes(events):
    """Collect module annotations recorded by the profiler's module scopes.

    The trace stores them as ``module::<path> [ClassName]`` in user_annotation
    (CPU range) and gpu_user_annotation (device range). Nothing is inferred if
    the capture has no such events.
    """
    gpu, cpu = [], []
    for event in events:
        if event.get("cat") not in ("user_annotation", "gpu_user_annotation"):
            continue
        name = event.get("name") or ""
        if not name.startswith(MODULE_PREFIX):
            continue
        start = event.get("ts", 0)
        entry = {"start": start, "end": start + event.get("dur", 0),
                 "name": name, "dur": event.get("dur", 0),
                 "pid": event.get("pid"), "tid": event.get("tid")}
        (gpu if event.get("cat") == "gpu_user_annotation" else cpu).append(entry)
    return gpu, cpu


def innermost(scope_list, start, end, pid=None, tid=None):
    """Smallest annotation covering the interval on the same thread."""
    candidates = [s for s in scope_list
                  if s["start"] <= start and s["end"] >= end
                  and (pid is None or s["pid"] == pid)
                  and (tid is None or s["tid"] == tid)]
    if not candidates:
        return None, None
    candidates.sort(key=lambda s: s["dur"])
    best = candidates[0]
    ambiguous = len(candidates) > 1 and candidates[1]["dur"] == best["dur"]
    return (None, "B") if ambiguous else (best["name"], "A")


def module_group(name):
    """Collapse per-layer indices so layers can be summed; keep the module path."""
    if not name:
        return None
    path = name[len(MODULE_PREFIX):] if name.startswith(MODULE_PREFIX) else name
    path = path.split(" [")[0]
    parts = ["*" if p.isdigit() else p for p in path.split(".")]
    return ".".join(parts)


def attribute(events):
    runtime, cpu = build_index(events)
    module_gpu, module_cpu = build_module_scopes(events)
    devices = [e for e in events
               if e.get("cat") in DEVICE_CATEGORIES and e.get("ph") == "X"]
    devices.sort(key=lambda e: e["ts"])

    rows = []
    for event in devices:
        correlation = (event.get("args") or {}).get("correlation")
        links = runtime.get(correlation, [])
        row = {
            "category": event.get("cat"),
            "kernel_name": event.get("name"),
            "correlation": correlation,
            "ts_us": event["ts"],
            "dur_us": event.get("dur", 0),
            "bytes": (event.get("args") or {}).get("bytes"),
            "external_id": None,
            "runtime_name": None,
            "direction": None,
            "direct_aten": None,
            "containing_ops": "",
            "evidence": "C",
            "module_path": None,
            "module_evidence": "none",
            "input_dims": shapes_of(event) or "Unknown",
        }
        start, end = event["ts"], event["ts"] + event.get("dur", 0)
        direct_aten_op = None
        if len(links) == 1:
            runtime_event = links[0]
            row["runtime_name"] = runtime_event.get("name")
            row["external_id"] = (runtime_event.get("args") or {}).get("External id")
            row["direction"] = direction_of(runtime_event.get("name"), event)
            ops = containing_ops(runtime_event, cpu)
            row["containing_ops"] = "|".join(op.get("name", "?") for op in ops)
            if len(ops) == 1:
                direct_aten_op = ops[0]
                row["direct_aten"] = ops[0].get("name")
                row["evidence"] = "A"
                # Input Dims live on the operator, not the device event; prefer it.
                op_dims = shapes_of(direct_aten_op)
                if op_dims is not None:
                    row["input_dims"] = op_dims
            else:
                row["evidence"] = "B"
        elif len(links) > 1:
            row["evidence"] = "B"
            row["runtime_name"] = "|".join(link.get("name", "?") for link in links)

        # Module attribution follows the native parent chain, not device-interval
        # containment: the innermost module annotation on the SAME thread that fully
        # contains the ATen op's CPU range. The GPU annotation is read only as a
        # corroboration flag, never as the primary assignment.
        if direct_aten_op is not None:
            op_start = direct_aten_op["ts"]
            op_end = op_start + direct_aten_op.get("dur", 0)
            pid = direct_aten_op.get("pid")
            tid = direct_aten_op.get("tid")
            cpu_name, cpu_grade = innermost(module_cpu, op_start, op_end, pid, tid)
            gpu_name, _ = innermost(module_gpu, start, end, pid, tid)
            row["module_path"] = cpu_name
            if cpu_grade == "B":
                row["module_evidence"] = "cpu-B-ambiguous"
            elif cpu_name and gpu_name == cpu_name:
                row["module_evidence"] = "cpu-" + cpu_grade + "+gpu-agree"
            elif cpu_name:
                row["module_evidence"] = "cpu-" + cpu_grade
            elif gpu_name:
                row["module_evidence"] = "gpu-only"
            else:
                row["module_evidence"] = "none"
        else:
            row["module_evidence"] = "none"
        rows.append(row)
    return rows


def summarise(rows):
    """Aggregate per (category, direction, direct ATen). Unlinked rows kept apart."""
    buckets = collections.defaultdict(lambda: {"count": 0, "dur_us": 0.0, "grades": set()})
    for row in rows:
        key = (row["category"], row["direction"] or "n/a", row["direct_aten"] or "unresolved")
        bucket = buckets[key]
        bucket["count"] += 1
        bucket["dur_us"] += row["dur_us"]
        bucket["grades"].add(row["evidence"])
    out = []
    for (category, direction, aten), bucket in sorted(
            buckets.items(), key=lambda item: (-item[1]["dur_us"], item[0])):
        out.append({"category": category, "direction": direction, "direct_aten": aten,
                    "count": bucket["count"], "dur_us": round(bucket["dur_us"], 3),
                    "grades": "".join(sorted(bucket["grades"]))})
    return out


FOCUS_TARGETS = ("aten::contiguous", "aten::clone", "aten::copy_", "aten::cat", "aten::addmm")


def module_summary(rows, top=15):
    """Device work grouped by module path, keeping category and operator separate."""
    buckets = collections.defaultdict(lambda: {"count": 0, "dur_us": 0.0, "grades": set()})
    for row in rows:
        group = module_group(row["module_path"]) or "no-module-scope"
        key = (group, row["category"], row["direct_aten"] or "unresolved")
        bucket = buckets[key]
        bucket["count"] += 1
        bucket["dur_us"] += row["dur_us"]
        bucket["grades"].add(row["module_evidence"])
    out = []
    for (group, category, aten), bucket in buckets.items():
        grades = sorted(g for g in bucket["grades"] if g != "none")
        out.append({"module_group": group, "category": category, "direct_aten": aten,
                    "count": bucket["count"], "dur_us": round(bucket["dur_us"], 3),
                    "module_evidence": "".join(grades) or "none"})
    out.sort(key=lambda r: -r["dur_us"])
    return out[:top]


def pair_summary(rows, top=None):
    """Raw (operator, module, kernel symbol) counts, with no name-based bucketing.

    A kernel's *symbol* is evidence, not an interpretation: the list is reported
    verbatim so a copy-family or Cijk_S symbol under aten::addmm is visible even
    though its category is ``kernel`` and its parent is the GEMM operator itself.
    """
    buckets = collections.defaultdict(lambda: {"count": 0, "dur_us": 0.0})
    for row in rows:
        key = (row["direct_aten"] or "unresolved",
               module_group(row["module_path"]) or "no-module-scope",
               row["kernel_name"] or "?")
        bucket = buckets[key]
        bucket["count"] += 1
        bucket["dur_us"] += row["dur_us"]
    out = [{"direct_aten": aten, "module_group": module, "kernel_name": name,
            "count": value["count"], "dur_us": round(value["dur_us"], 3)}
           for (aten, module, name), value in buckets.items()]
    out.sort(key=lambda r: -r["dur_us"])
    return out[:top] if top else out


def focus_summary(rows, targets=FOCUS_TARGETS):
    """Per-target split for the three sites under review, still category-separated.

    Nothing here implies cause: a target with zero gpu_memcpy means only that no
    direct link exists in this capture.
    """
    report = {}
    for target in targets:
        matched = [r for r in rows if r["direct_aten"] == target]
        buckets = collections.defaultdict(int)
        for row in matched:
            buckets[(row["category"], row["direction"] or "n/a")] += 1
        report[target] = {
            "device_events": len(matched),
            "dur_us": round(sum(r["dur_us"] for r in matched), 3),
            "by_category_direction": {f"{c}/{d}": n for (c, d), n in sorted(buckets.items())},
            "gpu_memcpy_events": sum(1 for r in matched if r["category"] == "gpu_memcpy"),
            "grades": "".join(sorted({r["evidence"] for r in matched})) or "-",
        }
    return report


def scoped_conclusion(summary, target_aten="aten::addmm"):
    """State only what this capture shows; never generalise beyond it."""
    copy_rows = [r for r in summary if r["category"] == "gpu_memcpy"]
    direct = [r for r in copy_rows if r["direct_aten"] == target_aten]
    unresolved = [r for r in copy_rows if r["direct_aten"] == "unresolved"]
    lines = []
    if not direct:
        lines.append(
            f"In THIS capture, no gpu_memcpy event resolves to a unique containing "
            f"{target_aten}. This does not exclude {target_aten} layout or epilogue "
            f"copies on another call path, in another capture, or hidden behind an "
            f"ambiguous link.")
    else:
        lines.append(
            f"In THIS capture, {sum(r['count'] for r in direct)} gpu_memcpy events "
            f"resolve to a unique containing {target_aten}; see the direction split "
            f"above.")
    if unresolved:
        lines.append(
            f"{sum(r['count'] for r in unresolved)} gpu_memcpy events have no unique "
            f"ATen parent and are NOT attributed to any operator.")
    return lines


def iter_traces(source, trace_filter=None):
    """Yield (member name, raw bytes). Accepts a tarball or a directory of traces.

    The traces are read-only inputs; nothing is extracted to disk and no
    profiler is re-run here.
    """
    if source.is_dir():
        for file in sorted(source.rglob("*.trace.json")):
            name = file.relative_to(source).as_posix()
            if trace_filter and not any(token in name for token in trace_filter):
                continue
            yield name, file.read_bytes()
        return
    with tarfile.open(source) as archive:
        members = [m for m in archive.getmembers() if m.name.endswith(".trace.json")]
        if trace_filter:
            members = [m for m in members
                       if any(token in m.name for token in trace_filter)]
        for member in sorted(members, key=lambda m: m.name):
            yield member.name, archive.extractfile(member).read()


def analyse_archive(path, out_dir, trace_patterns=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        source_kind, source_hash = "directory", None
    else:
        source_kind, source_hash = "archive", sha256_bytes(path.read_bytes())
    report = {"source": path.name, "source_kind": source_kind,
              "archive_sha256": source_hash, "traces": [],
              "note": "One source per run; rows are never merged across sources."}
    for member_name, raw in iter_traces(path, trace_patterns):
        events = json.loads(raw).get("traceEvents", [])
        rows = attribute(events)
        summary = summarise(rows)
        covered = sum(1 for r in rows if r["module_path"])
        modules = module_summary(rows)
        pairs = pair_summary(rows)
        entry = {"trace": member_name, "trace_sha256": sha256_bytes(raw),
                 "device_events": len(rows), "summary": summary,
                 "focus": focus_summary(rows),
                 "modules": modules,
                 "pairs": pairs[:400],
                 "pairs_truncated": max(0, len(pairs) - 400),
                 "module_coverage": round(covered / len(rows), 4) if rows else 0.0,
                 "conclusion": scoped_conclusion(summary),
                 "shape_available": any(r["input_dims"] != "Unknown" for r in rows)}
        report["traces"].append(entry)

        stem = Path(member_name).name.replace(".trace.json", "")
        with (out_dir / f"{stem}-events.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["category"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{stem}: {len(rows)} device events, shapes recorded={entry['shape_available']}, "
              f"module coverage={entry['module_coverage']:.1%}")
        for target, data in entry["focus"].items():
            print(f"  {target:<20} events={data['device_events']:<5} "
                  f"gpu_memcpy={data['gpu_memcpy_events']:<4} "
                  f"grades={data['grades']}  {data['by_category_direction']}")
        print("  --- top module groups by device time ---")
        for row in modules[:6]:
            print(f"    {row['module_group'][:40]:<40} {row['category']:<10} "
                  f"{row['direct_aten']:<18} n={row['count']:<5} {row['dur_us']:>10.1f}us")
        for target in FOCUS_TARGETS:
            symbols = [p for p in pairs if p["direct_aten"] == target]
            if not symbols:
                continue
            distinct = len({p["kernel_name"] for p in symbols})
            print(f"  --- {target}: {distinct} distinct kernel symbols (top 8 by device time) ---")
            for p in symbols[:8]:
                print(f"    {p['kernel_name'][:58]:<58} {p['module_group'][:26]:<26} "
                      f"n={p['count']:<5} {p['dur_us']:>10.1f}us")
        for line in entry["conclusion"]:
            print("  " + line)
    (out_dir / "attribution.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_dir / 'attribution.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path,
                        help="a .tar.gz archive or a directory containing *.trace.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-filter", nargs="*", default=None,
                        help="only traces whose member name contains one of these tokens")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    if not source.exists():
        print(f"missing source: {source}", file=sys.stderr)
        return 2
    analyse_archive(source, args.output.expanduser().resolve(), args.trace_filter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
