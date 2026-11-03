"""Offline summary of bounded replay traces, with empirical role correspondence."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from current_fp32_kernel_map import launch_key
from module_report import union_us


def read(path):
    return json.loads(path.read_text())


def summarize(events, roles):
    launches = sorted((event for event in events if event.get('ph') == 'X'
                       and event.get('cat') in ('cuda_runtime', 'hip_runtime')
                       and event.get('name') == 'hipGraphLaunch'), key=lambda event: event['ts'])
    counts = Counter(event.get('args', {}).get('correlation') for event in launches)
    # Edge replays are most exposed to profiler start/stop perturbations.
    interior = launches[1:-1]
    correlations = {event.get('args', {}).get('correlation') for event in interior
                    if counts[event.get('args', {}).get('correlation')] == 1
                    and event.get('args', {}).get('correlation') is not None}
    groups = defaultdict(list)
    excluded = 0
    seen = set()
    duplicates = 0
    for event in events:
        if event.get('ph') != 'X' or event.get('cat') not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        correlation = event.get('args', {}).get('correlation')
        if correlation not in correlations:
            excluded += 1
            continue
        identity = (event['name'], event['cat'], event['ts'], event['dur'],
                    event.get('pid'), event.get('tid'), json.dumps(event.get('args', {}), sort_keys=True))
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        groups[correlation].append(event)
    strict, correspondence, kernel_rows = defaultdict(float), defaultdict(float), {}
    for activities in groups.values():
        for event in activities:
            kind = event['cat']
            key = launch_key(event)
            if kind != 'kernel':
                role = symbol_role = kind
            else:
                role = roles['mapping'].get(key, 'unresolved')
                symbol_role = roles['unique_symbol_roles'].get(event['name'], 'unresolved')
            strict[role] += event['dur']
            correspondence[symbol_role] += event['dur']
            identity = (event['name'], kind, key)
            row = kernel_rows.setdefault(identity, dict(name=event['name'], activity=kind, role=role,
                observed_symbol_role=symbol_role, launch_key=key, count=0, cumulative_us=0.0))
            row['count'] += 1
            row['cumulative_us'] += event['dur']
    steps = len(groups)
    all_us = sum(strict.values())
    spans = []
    for launch in interior:
        activities = groups.get(launch.get('args', {}).get('correlation'), [])
        if not activities:
            continue
        begin = min(event['ts'] for event in activities)
        end = max(event['ts'] + event['dur'] for event in activities)
        active = union_us((event['ts'], event['ts'] + event['dur']) for event in activities)
        streams = sorted({(event.get('args', {}).get('device'), event.get('args', {}).get('stream'))
                          for event in activities}, key=str)
        spans.append(dict(first_device_ts_us=begin, last_device_end_us=end,
                          recorded_device_union_us=active, observed_span_us=end - begin,
                          uncovered_inside_span_us=end - begin - active,
                          streams=streams, host_api_ts_us=launch['ts'], host_api_end_us=launch['ts'] + launch['dur']))
    gaps = [dict(captured_gap_us=right['first_device_ts_us'] - left['last_device_end_us'],
                 next_host_api_end_minus_previous_device_end_us=right['host_api_end_us'] - left['last_device_end_us'])
            for left, right in zip(spans, spans[1:])]
    return dict(
        status='observed' if steps else 'unavailable', graph_launches=len(launches),
        interior_launches=len(interior), interior_launches_with_device_records=steps,
        excluded_edge_or_unassociated_device_records=excluded,
        duplicate_device_records=duplicates,
        device_records_per_replay=[len(groups.get(event.get('args', {}).get('correlation'), []))
                                   for event in interior],
        host_api_us=[event['dur'] for event in interior],
        cumulative_device_us=all_us,
        strict_role_us_per_replay={key: value / steps for key, value in strict.items()} if steps else {},
        unique_symbol_correspondence_us_per_replay={key: value / steps for key, value in correspondence.items()} if steps else {},
        strict_duration_coverage=(1 - strict['unresolved'] / all_us) if all_us else None,
        unique_symbol_duration_coverage=(1 - correspondence['unresolved'] / all_us) if all_us else None,
        replay_activity_spans=spans, between_replay_captured_gaps=gaps,
        kernels=sorted(kernel_rows.values(), key=lambda row: -row['cumulative_us']),
    )


def review(root, selected_loads=None):
    if (root / 'failure.json').exists() and not selected_loads:
        raise ValueError('Collection failed. Inspect failure.json before interpreting partial results')
    cases = read(root / 'cases.json')
    collection_complete = not (root / 'failure.json').exists() and all(
        (root / case['id'] / 'result.json').exists() for case in cases)
    if not collection_complete and not selected_loads:
        raise ValueError('Collection incomplete. Select completed loads explicitly with --load')
    if selected_loads:
        if len(set(selected_loads)) != len(selected_loads) or set(selected_loads) - {case['id'] for case in cases}:
            raise ValueError('Unknown or duplicate load selection')
        cases = [case for case in cases if case['id'] in selected_loads]
    rows = []
    for case in cases:
        folder = root / case['id']
        result, plain = read(folder / 'result.json'), read(folder / 'unprofiled.json')
        if not result['full_token_match'] or plain['output'] != case['reference_outputs']:
            raise ValueError('Full Token check failed')
        if tuple((result['route']['batch'], result['route']['capacity'])) != (
            case['batch_size'], case['prefix_tokens'] + case['new_tokens']
        ):
            raise ValueError('Request capacity changed')
        roles = read(folder / 'kernel-map/roles.json')
        windows = []
        for window in result['windows']:
            summary = summarize(read(root / window['trace'])['traceEvents'], roles)
            if summary['graph_launches'] != 8 or summary['interior_launches_with_device_records'] != 6:
                summary['status'] = 'partial'
            summary.update(first_replay=window['first_replay'], last_replay=window['last_replay'])
            path = (root / window['trace']).with_suffix('.kernels.csv')
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['name', 'activity', 'role',
                    'observed_symbol_role', 'launch_key', 'count', 'cumulative_us'])
                writer.writeheader()
                writer.writerows(summary.pop('kernels'))
            windows.append(summary)
        rows.append(dict(load=case['id'], unprofiled_diagnostic_seconds=plain['seconds'],
            unprofiled_decode_device_span_ms=plain['decode_device_span_ms'],
            unprofiled_request_setup_device_span_ms=plain['request_setup_device_span_ms'],
            unprofiled_host_submit_us_per_replay=plain['host_submit_us_per_replay'],
            windows=windows, eager_layer_observations=roles['eager_per_layer_device_us'],
            role_mapping_counts=roles['counts']))
    report = dict(loads=rows, collection_complete=collection_complete, selected_loads=selected_loads, scope=[
        'Each window retains full generation, exact public tokens, capacity and current dispatch.',
        'Device activity correlation identifies a replay, not an internal CPU operator or model layer.',
        'Strict roles require exact full symbol, grid, block and unique eager call-site correspondence.',
        'Unique-symbol columns are empirical correspondence with the auxiliary eager step. They are not '
        'verified Graph CPU/module attribution. Missing launch configuration is not reconstructed.',
        'Per-layer eager observations are not per-layer replay latency. Cumulative device activity is not wall time.',
        'Short windows and one unprofiled sample cannot establish full-generation gain, occupancy, '
        'bandwidth saturation, host starvation, or an end-to-end Amdahl fraction.',
        'No full-generation percentage or performance pass is inferred by this offline summary.',
        'Uncovered intervals describe gaps between captured activity records, not proven physical device idle. '
        'API/device timestamp relationships rely on the profiler clock alignment. '
        'No traced gap fraction is multiplied by the unprofiled generation duration.',
    ])
    filename = 'partial-summary.json' if selected_loads else 'summary.json'
    (root / filename).write_text(json.dumps(report, indent=2) + '\n')
    for row in rows:
        print(row['load'], 'full generation diagnostic', row['unprofiled_diagnostic_seconds'], 's')
        for window in row['windows']:
            print('  replays', window['first_replay'], window['last_replay'], window['status'],
                  'unique-symbol correspondence us/replay', window['unique_symbol_correspondence_us_per_replay'])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurement', type=Path)
    parser.add_argument('--load', action='append', help='Explicitly review completed loads from a partial collection.')
    args = parser.parse_args()
    review(args.measurement, args.load)
