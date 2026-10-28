#!/usr/bin/env python3
"""Summarize only this run's saved official timings and compile diagnostics."""
import json
from pathlib import Path
import statistics
import sys


def main():
    root = Path(sys.argv[1]).resolve()
    for path in sorted(root.glob('bench/*/*/result.json')):
        data = json.loads(path.read_text())
        print(path.relative_to(root), 'status=', data['status'], 'commit=', data['git_commit'])
        for row in data['loads']:
            runs = row['runs']
            if runs:
                print(row['load_id'], 'times_s=', [r['time_s'] for r in runs],
                      'mean_s=', statistics.mean(r['time_s'] for r in runs),
                      'same/total=', [(r['same'], r['total']) for r in runs])
    diagnostic = root / 'diagnostic.json'
    if diagnostic.exists():
        data = json.loads(diagnostic.read_text())
        print('Diagnostic:', data['status'])
        for row in data['loads']:
            print(row['load_id'], 'reuse_mean_s=', row.get('reuse_mean_s'),
                  'reuse_no_new_compilation=', row.get('reuse_had_no_new_compilation'))
    for path in sorted(root.glob('*backend.json')):
        data = json.loads(path.read_text())
        print(path.name, 'backend_invocations=', data['backend_invocations'],
              'backend_compile_s=', data['backend_compile_s'],
              'dynamo_counter_delta=', data.get('dynamo_counter_delta'))
    print('Backend invocations include initial graphs and recompiles; see Torch recompiles logs for guard reasons.')
    print('Official measured calls may still compile: inspect benchmark.log; do not subtract compile time from timings.')


if __name__ == '__main__':
    main()
