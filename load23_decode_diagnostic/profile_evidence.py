"""Rebuild the paired-window report offline from the raw trace and run records."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

FIRST = 64
COUNT = 8
LABEL = 'load23.graph.replays_64_to_71'
LOADS = ('load2_b8_l32_g256', 'load3_b4_l32_g512')
SYMBOLS = ('_project', '_partial', '_finish', '_decode')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(trace):
    events = [row for row in trace['traceEvents'] if row.get('ph') == 'X']
    scopes = [row for row in events if row.get('cat') == 'user_annotation' and row['name'] == LABEL]
    if len(scopes) != 1:
        raise ValueError('Expected one explicit replay window')
    runtime = defaultdict(list)
    launches = 0
    for row in events:
        if row.get('cat') in ('cuda_runtime', 'cuda_driver'):
            correlation = row.get('args', {}).get('correlation')
            if correlation:
                runtime[correlation].append(row['name'])
            if row['name'] in ('hipGraphLaunch', 'cudaGraphLaunch'):
                launches += 1
    rows = defaultdict(lambda: [0, 0.0, 0, 0.0])
    unmatched = Counter()
    for row in events:
        category = row.get('cat')
        if category not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        count = rows[(category, row['name'])]
        duration = float(row['dur'])
        count[0] += 1
        count[1] += duration
        if category != 'kernel':
            continue
        matches = runtime.get(row.get('args', {}).get('correlation'), [])
        if matches in (['hipGraphLaunch'], ['cudaGraphLaunch']):
            count[2] += 1
            count[3] += duration
        else:
            unmatched['missing' if not matches else 'ambiguous' if len(matches) > 1 else 'other_runtime'] += 1
    kernels = [row for (category, _), row in rows.items() if category == 'kernel']
    observed = sum(row[0] for row in kernels)
    linked = sum(row[2] for row in kernels)
    observed_us = sum(row[1] for row in kernels)
    linked_us = sum(row[3] for row in kernels)
    coverage = dict(graph_launches=launches, observed_kernels=observed, graph_linked_kernels=linked,
                    observed_kernel_us=observed_us, graph_linked_kernel_us=linked_us,
                    linked_count_pct=100 * linked / observed if observed else None,
                    linked_duration_pct=100 * linked_us / observed_us if observed_us else None,
                    unlinked=dict(unmatched),
                    graph_linkage=('unavailable' if not linked else
                                   'partial' if linked < observed or launches != COUNT else 'all_observed'),
                    graph_kernel_capture_coverage='unknown',
                    operator_attribution='unavailable: graph launch correlation identifies the replay only')
    symbols = {}
    for name in SYMBOLS:
        _, _, count, us = rows.get(('kernel', name), [0, 0, 0, 0])
        symbols[name] = dict(graph_linked_count=count, expected_from_bindings=27 * COUNT,
                             cumulative_us_per_replay=us / COUNT if count else None)
    return coverage, symbols, rows


def review(folder, write_csv=False):
    from full_step_graph_common import check_progress

    accepted = read(ROOT / 'fc_out_full/prerequisite.json')
    cases = {c['id']: c for c in read(ROOT / 'public_test_data/public_cases.json')['loads']}
    report = []
    for load in LOADS:
        case = cases[load]
        path = folder / load
        result = read(path / 'result.json')
        batch, length, tokens = shape = [case[k] for k in ('batch_size', 'prefix_tokens', 'new_tokens')]
        if (result['load'], result['shape'], result['replay_start'], result['replays_profiled']) != (
                load, shape, FIRST, COUNT) or result['status'] != 'completed':
            raise ValueError('Unexpected replay window or request')
        progress = []
        for tag, outputs in (('event-only', 'event-only-outputs.json'), ('profiled', 'outputs.json')):
            if read(path / outputs) != case['reference_outputs']:
                raise ValueError('Saved public Token outputs differ')
            diagnostics = read(path / (tag + '-progress.json'))
            check_progress(diagnostics, 'C', batch, length, tokens)
            progress.append(diagnostics)
        if progress[0] != progress[1]:
            raise ValueError('Graph/KV progress differs between the two requests')
        identity = read(path / 'identity.json')
        if (not identity['parameters_fp32']
                or any(identity[k] != v for k, v in accepted['runtime_identity'].items())):
            raise ValueError('Saved FP32 runtime identity differs')
        for role, digest in accepted['candidate_kernels'][str(batch)].items():
            artifact = path / f'b{batch}-{role}.hsaco'
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                raise ValueError('Saved split-K4 artifact differs: ' + role)
        window = result['event_only_window_ms']
        if (not math.isfinite(window) or window <= 0
                or read(path / 'event-only-window.json') != dict(replay_start=FIRST, replays=COUNT, elapsed_ms=window)):
            raise ValueError('Invalid event window')
        coverage, symbols, rows = summarize(read(path / 'decode.trace.json'))
        if write_csv:
            with (path / 'observed-device-activities.csv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['type', 'symbol', 'observed_count', 'observed_us',
                                 'graph_linked_count', 'graph_linked_us'])
                for (category, symbol), counts in sorted(rows.items(), key=lambda item: -item[1][1]):
                    writer.writerow([category, symbol, *counts])
        report.append(dict(load=load, shape=shape, replay_indices=[FIRST, FIRST + COUNT - 1],
                           event_ms_per_replay=window / COUNT, coverage=coverage, symbol_observations=symbols))
    return report
