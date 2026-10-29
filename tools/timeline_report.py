"""Offline Kineto Chrome trace analysis; no module attribution or HW counters."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

DEVICE_CATEGORIES = {'kernel', 'gpu_memcpy', 'gpu_memset'}
RUNTIME_CATEGORIES = {'cuda_runtime', 'hip_runtime'}


def intervals_union(intervals):
    merged = []
    for begin, end in sorted(intervals):
        if not merged or begin > merged[-1][1]:
            merged.append([begin, end])
        else:
            merged[-1][1] = max(end, merged[-1][1])
    return merged


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(count=0, min_us=None, mean_us=None, p50_us=None, p95_us=None, max_us=None)
    return dict(count=len(values), min_us=values[0], mean_us=statistics.mean(values),
                p50_us=statistics.median(values), p95_us=values[math.ceil(.95 * len(values)) - 1],
                max_us=values[-1])


def event_interval(event):
    begin, duration = float(event['ts']), float(event['dur'])
    if not math.isfinite(begin) or not math.isfinite(duration) or duration < 0:
        raise ValueError('Invalid trace timestamp/duration')
    return begin, begin + duration


def correlation(event):
    value = event.get('args', {}).get('correlation')
    return None if value is None else str(value)


def analyze_trace(path):
    trace = json.loads(Path(path).read_text())
    events = trace['traceEvents']
    categories = Counter(str(event.get('cat')) for event in events)
    device_events = defaultdict(list)
    runtime_events = []
    kernels = defaultdict(list)
    runtime_by_id = defaultdict(list)
    for event in events:
        if event.get('ph') != 'X':
            continue
        category = event.get('cat')
        if category in RUNTIME_CATEGORIES:
            event_interval(event)
            runtime_events.append(event)
            corr = correlation(event)
            if corr is not None:
                runtime_by_id[corr].append(event)
        elif category in DEVICE_CATEGORIES:
            event_interval(event)
            device = event.get('args', {}).get('device', event.get('pid'))
            if device is None:
                raise ValueError('Device activity has no device identity')
            device_events[str(device)].append(event)
            if category == 'kernel':
                kernels[event['name']].append(float(event['dur']))
    device_rows = []
    gaps = []
    for device, rows in sorted(device_events.items()):
        merged = intervals_union([event_interval(event) for event in rows])
        span = merged[-1][1] - merged[0][0]
        active = sum(end - begin for begin, end in merged)
        local_gaps = [dict(device=device, begin_us=left[1], end_us=right[0], duration_us=right[0] - left[1])
                      for left, right in zip(merged, merged[1:])]
        gaps.extend(local_gaps)
        device_rows.append(dict(device=device, activities=len(rows),
                                kernels=sum(event['cat'] == 'kernel' for event in rows),
                                copies_or_memsets=sum(event['cat'] != 'kernel' for event in rows),
                                first_activity_us=merged[0][0], last_activity_us=merged[-1][1],
                                activity_span_us=span, activity_union_us=active,
                                internal_gap_us=sum(row['duration_us'] for row in local_gaps),
                                internal_gap_fraction=(span - active) / span if span else None,
                                gaps=distribution([row['duration_us'] for row in local_gaps])))
    runtime_grouped = defaultdict(list)
    runtime_threads = defaultdict(list)
    for event in runtime_events:
        runtime_grouped[event['name']].append(float(event['dur']))
        runtime_threads[str((event['pid'], event['tid']))].append(event_interval(event))
    links = Counter(unique=0, missing=0, ambiguous=0, non_launch=0, negative_start_delay=0)
    start_delays, end_delays = [], []
    for rows in device_events.values():
        for event in rows:
            if event['cat'] != 'kernel':
                continue
            corr = correlation(event)
            matches = runtime_by_id.get(corr, []) if corr is not None else []
            if not matches:
                links['missing'] += 1
            elif len(matches) != 1:
                links['ambiguous'] += 1
            elif 'launch' not in matches[0]['name'].lower():
                links['non_launch'] += 1
            else:
                launch = matches[0]
                links['unique'] += 1
                delta = float(event['ts']) - float(launch['ts'])
                start_delays.append(delta)
                end_delays.append(delta - float(launch['dur']))
                if delta < 0:
                    links['negative_start_delay'] += 1
    kernel_rows = [dict(name=name, calls=len(values), total_us=sum(values), **{
        k: v for k, v in distribution(values).items() if k != 'count'}) for name, values in kernels.items()]
    runtime_rows = [dict(name=name, calls=len(values), total_us=sum(values), **{
        k: v for k, v in distribution(values).items() if k != 'count'}) for name, values in runtime_grouped.items()]
    kernel_count = sum(len(values) for values in kernels.values())
    return dict(status='recorded' if kernel_count else 'unavailable', categories=dict(categories),
                kernel_count=kernel_count, devices=device_rows,
                runtime_thread_union_us={key: sum(end-begin for begin, end in intervals_union(intervals))
                                         for key, intervals in runtime_threads.items()},
                correlation=dict(links), correlation_coverage=links['unique']/kernel_count if kernel_count else None,
                kernel_start_minus_launch_start=distribution(start_delays),
                kernel_start_minus_launch_end=distribution(end_delays),
                kernels=sorted(kernel_rows, key=lambda row: row['total_us'], reverse=True),
                runtime=sorted(runtime_rows, key=lambda row: row['total_us'], reverse=True),
                gaps=sorted(gaps, key=lambda row: row['duration_us'], reverse=True),
                limits=['Internal gaps are intervals without captured kernel/copy/memset activity between '
                        'first and last captured activity; not device utilization or proof of CPU starvation.',
                        'Launch differences use only unique trace-provided correlation; queue backlog and '
                        'trace clock alignment affect them. Signed differences are preserved, not clamped.',
                        'Runtime API unions are per CPU thread, not CPU operator Self or model CPU overhead.',
                        'Overlapping kernel durations must not be added to estimate device wall time. '
                        'GPU annotations and flow events are excluded; no module ownership inferred.'])


def write_report(trace_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    report = analyze_trace(trace_path)
    for name in ('kernels', 'runtime', 'gaps'):
        rows = report.pop(name)
        if rows:
            with (output_dir / f'{name}.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (output_dir / 'timeline.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
