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
    """Return the recorded shapes, or None. Never infer from source."""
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


def attribute(events):
    runtime, cpu = build_index(events)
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
            "input_dims": shapes_of(event) or "Unknown",
        }
        if len(links) == 1:
            runtime_event = links[0]
            row["runtime_name"] = runtime_event.get("name")
            row["external_id"] = (runtime_event.get("args") or {}).get("External id")
            row["direction"] = direction_of(runtime_event.get("name"), event)
            ops = containing_ops(runtime_event, cpu)
            row["containing_ops"] = "|".join(op.get("name", "?") for op in ops)
            if len(ops) == 1:
                row["direct_aten"] = ops[0].get("name")
                row["evidence"] = "A"
            else:
                row["evidence"] = "B"
        elif len(links) > 1:
            row["evidence"] = "B"
            row["runtime_name"] = "|".join(link.get("name", "?") for link in links)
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


FOCUS_TARGETS = ("aten::contiguous", "aten::cat", "aten::addmm")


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
        entry = {"trace": member_name, "trace_sha256": sha256_bytes(raw),
                 "device_events": len(rows), "summary": summary,
                 "focus": focus_summary(rows),
                 "conclusion": scoped_conclusion(summary),
                 "shape_available": any(r["input_dims"] != "Unknown" for r in rows)}
        report["traces"].append(entry)

        stem = Path(member_name).name.replace(".trace.json", "")
        with (out_dir / f"{stem}-events.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["category"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{stem}: {len(rows)} device events, shapes recorded={entry['shape_available']}")
        for target, data in entry["focus"].items():
            print(f"  {target:<20} events={data['device_events']:<5} "
                  f"gpu_memcpy={data['gpu_memcpy_events']:<4} "
                  f"grades={data['grades']}  {data['by_category_direction']}")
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
