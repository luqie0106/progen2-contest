#!/usr/bin/env python3
"""Summarize exactly one run; keep timing, compile attribution, and profile limits."""
import csv
import json
from pathlib import Path
import statistics
import sys


def summarize(root):
    root = root.resolve()
    commit_file = root / 'commit.txt'
    commit = commit_file.read_text().strip() if commit_file.exists() else None
    report = dict(purpose='run_report_not_acceptance', git_commit=commit,
                  benchmarks=[], profiles=[], comparisons=[], warnings=[], calls=[])
    grouped = {}
    for path in sorted(root.glob('bench/*/*/result.json')):
        data = json.loads(path.read_text())
        label = path.parent.parent.name
        entry = dict(file=str(path.relative_to(root)), label=label, status=data['status'],
                     git_commit=data.get('git_commit'), solution_metadata=data.get('solution_metadata'), loads=[])
        report['benchmarks'].append(entry)
        if commit and data.get('git_commit') != commit:
            report['warnings'].append(f'Commit mismatch: {entry["file"]}')
        if data['status'] != 'completed':
            report['warnings'].append(f'Benchmark incomplete: {entry["file"]}')
        kind = 'baseline' if Path(data['submission']).name == 'baseline' else 'candidate'
        for row in data['loads']:
            runs = row['runs']
            times = [r['time_s'] for r in runs]
            if not times:
                continue
            mean = statistics.mean(times)
            compile_rows = [r.get('compile') for r in runs]
            available = all(c is not None and c.get('available') for c in compile_rows)
            new_calls = sum(c['new_backend_invocations'] for c in compile_rows) if available else None
            breaks = (sum(c['new_graph_breaks'] for c in compile_rows)
                      if available and all(c.get('new_graph_breaks') is not None for c in compile_rows) else None)
            workload = (row['load_id'], row['batch_size'], row['prefix_tokens'], row['new_tokens'])
            summary = dict(load_id=row['load_id'], workload=list(workload), times_s=times, mean_s=mean, min_s=min(times), max_s=max(times),
                           sample_cv_pct=statistics.stdev(times) / mean * 100 if len(times) > 1 else None,
                           same_total=[[r['same'], r['total']] for r in runs],
                           measured_compile_available=available, measured_backend_calls=new_calls,
                           measured_graph_breaks=breaks)
            entry['loads'].append(summary)
            grouped.setdefault(workload, {}).setdefault(kind, []).extend(times)
            print(f"{label} {row['load_id']}: mean={mean:.6f}s, range={min(times):.6f}..{max(times):.6f}, "
                  f"measured compile calls={new_calls if available else 'unavailable'}, same/total={summary['same_total']}")
            if any(r['same'] != r['total'] for r in runs):
                report['warnings'].append(f'{label}/{row["load_id"]}: generation consistency differs from reference; counts retained.')
            if new_calls or breaks:
                report['warnings'].append(f'{label}/{row["load_id"]}: compilation/graph break in measured calls; timing retained.')
        for call in data.get('compile_recording', {}).get('calls', []):
            report['calls'].append(dict(stage=label, **call))
    for workload, groups in grouped.items():
        load_id = workload[0]
        if 'baseline' in groups and 'candidate' in groups:
            b = statistics.mean(groups['baseline'])
            c = statistics.mean(groups['candidate'])
            change = (c / b - 1) * 100
            report['comparisons'].append(dict(load_id=load_id, workload=list(workload), baseline_mean_s=b, candidate_mean_s=c,
                                              elapsed_change_pct=change,
                                              note='All process samples retained; ABBA order remains in stages.jsonl.'))
            print(f'COMPARE {load_id}: elapsed change={change:+.2f}%')
    diagnostic = root / 'diagnostic.json'
    if diagnostic.exists():
        data = json.loads(diagnostic.read_text())
        report['diagnostic_status'] = data['status']
        print('Diagnostic:', data['status'])
        for row in data['loads']:
            print(row['load_id'], 'reuse_mean_s=', row.get('reuse_mean_s'),
                  'reuse_no_new_compilation=', row.get('reuse_had_no_new_compilation'))
    for path in sorted((root / 'profile').rglob('metadata.json')):
        data = json.loads(path.read_text())
        entry = dict(file=str(path.relative_to(root)), status=data['status'], options=data['options'],
                     solution_metadata=data.get('solution_metadata'), loads=data['loads'])
        report['profiles'].append(entry)
        if data['options'].get('module_scopes'):
            report['warnings'].append(f'Profile uses module hooks: {entry["file"]}')
        for row in data['loads']:
            for call in row.get('compile_calls', []):
                report['calls'].append(dict(stage=str(path.parent.relative_to(root)), **call))
            print(f"PROFILE {path.parent.name}/{row['id']}: hooks={row.get('module_scopes')}, "
                  f"wall={row.get('profiled_wall_time_s')}, device activities={row.get('device_activity_count')}")
    for path in sorted(root.glob('*backend.json')):
        data = json.loads(path.read_text())
        print(path.name, 'entries=', data.get('compiler_entrypoints'), 'backend calls=', data['backend_invocations'],
              'backend compile s=', data['backend_compile_s'])
    report['limits'] = ['Backend callbacks are not kernel counts; no callbacks do not prove hardware stability.',
                        'Profiler tensor allocation is not DRAM traffic; event sums are not device wall time.',
                        'Old runs without per-call compile recording remain unavailable, not zero.']
    for warning in report['warnings']:
        print('WARNING:', warning)
    for limit in report['limits']:
        print(limit)
    return report


def main():
    root = Path(sys.argv[1]).resolve()
    report = summarize(root)
    (root / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    fields = ['stage', 'load_id', 'phase', 'iteration', 'elapsed_s', 'available', 'new_backend_invocations',
              'new_recompilation_events', 'new_graph_breaks', 'backend_compile_s', 'error']
    with (root / 'compile-calls.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(report['calls'])


if __name__ == '__main__':
    main()
