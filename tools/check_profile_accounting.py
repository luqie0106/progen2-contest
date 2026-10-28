#!/usr/bin/env python3
"""Check saved report accounting without loading torch or running inference."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def total(rows, key):
    return sum(float(row[key]) for row in rows if row[key] != '')


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-8, abs_tol=1e-5)


def check_run(run):
    metadata = json.loads((run / 'metadata.json').read_text())
    results = []
    for load in metadata['loads']:
        report = load.get('module_report')
        if report is None:
            continue
        load_id = load['id']
        hierarchy = report['hierarchy']
        expected = hierarchy['accounting']
        nodes = [row for row in read_csv(run / f'{load_id}.hierarchy.csv') if row['view'] == 'grouped']
        modules = read_csv(run / f'{load_id}.modules.csv')
        ops = read_csv(run / f'{load_id}.module_ops.csv')
        kernels = [row for row in nodes if row['kind'] == 'kernel']
        checks = dict(expected['checks'])
        checks.update(
            run_completed=metadata['status'] == 'completed' and load['status'] == 'completed',
            device_accounting_available=report['dcu_status'] == 'not_requested' or expected['status'] == 'pass',
            module_csv_self=close(total(modules, 'dcu_self_us'), expected['module_self_us']),
            op_csv_self=close(total(ops, 'dcu_self_us'), expected['operator_self_us']),
            hierarchy_kernel_count=int(total(kernels, 'calls')) == expected['kernel_events'],
            hierarchy_kernel_duration=close(total(kernels, 'dcu_self_us'), expected['kernel_duration_us']),
            hierarchy_module_self=close(total([r for r in nodes if r['kind'] == 'module'], 'dcu_self_us'),
                                        expected['module_self_us']),
        )
        counts = report['event_counts']
        if load.get('device_activity_status') is not None:
            devices = read_csv(run / f'{load_id}.device.csv')
            parsed_count = int(total(devices, 'calls'))
            checks['device_csv_metadata_count'] = parsed_count == load['device_activity_count']
            checks['device_csv_metadata_duration'] = close(total(devices, 'total_device_us'), load['device_activity_sum_us'])
            if report['raw_kineto_available'] and report['cpu_tree_available']:
                # device.csv preserves records; hierarchy deduplicates identities.
                checks['raw_vs_device_csv_count'] = parsed_count == (
                    counts.get('unique_device_events', 0) + counts.get('duplicate_device_records', 0)
                    + counts.get('missing_link_fields', 0))
        results.append(dict(id=load_id, dcu_attribution=report['dcu_status'],
                            coverage=hierarchy['coverage'], checks=checks,
                            accounting_available=expected['status'] not in ('unavailable', 'partial'),
                            passed=all(checks.values())))
    return dict(run=str(run), loads=results,
                passed=bool(results) and all(row['passed'] for row in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Exact run directory printed by profile_inference.py')
    args = parser.parse_args()
    result = check_run(args.run.expanduser().resolve())
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
