#!/usr/bin/env python3
"""Validate saved FP32 precision/ABBA artifacts; never change benchmark timing."""
import argparse
import json
import math
from pathlib import Path
import statistics

GROUPS = ('A1', 'B1', 'B2', 'A2')
VARIANTS = ('eager', 'custom-gelu', 'compile-gelu', 'compile-mlp')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def one(root, filename):
    paths = list(root.glob('*/' + filename))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {filename} below {root}, found {len(paths)}')
    return paths[0]


def check_precision(root, cases):
    summary_path = one(root / 'precision', 'summary.json')
    folder = summary_path.parent
    metadata, summary = read(folder / 'metadata.json'), read(summary_path)
    if metadata['status'] != 'completed' or not metadata['full_workloads']:
        raise ValueError('Full precision diagnostic must complete')
    rows = summary['loads']
    if len(rows) != len(cases) or {r['load_id'] for r in rows} != set(cases):
        raise ValueError('Precision workload coverage differs from official cases')
    for row in rows:
        case = cases[row['load_id']]
        total = int(case['batch_size']) * int(case['new_tokens'])
        if (row['same'] != total or row['total'] != total or
                row['public_reference_same'] != total or row['public_reference_total'] != total):
            raise ValueError(f"Token acceptance failed: {row['load_id']}")
    if summary['all_exact'] is not True:
        raise ValueError('Candidate differs from FP32 reference')
    for role in ('reference', 'candidate'):
        if read(folder / f'{role}_metadata.json')['parameter_dtypes'] != ['torch.float32']:
            raise ValueError(f'{role} parameters are not all FP32')
    return metadata['git_commit']


def summarize(root, cases):
    commit = check_precision(root, cases)
    config = read(root / 'configuration.json')
    variant = config['variant']
    if variant not in VARIANTS or config['dtype'] != 'float32':
        raise ValueError('Unsupported candidate configuration')
    results = {}
    for group in GROUPS:
        result = read(one(root / group / 'results', 'result.json'))
        if result['status'] != 'completed' or result['git_commit'] != commit:
            raise ValueError(f'{group}: incomplete result or commit mismatch')
        if result['warmup_per_load'] != 3 or result['repeat_per_load'] != 5:
            raise ValueError(f'{group}: expected official warmup/repeat settings')
        info = result['solution_metadata']
        if group.startswith('B'):
            if info.get('mlp_variant') != variant or info.get('mlp_dtype') != 'float32':
                raise ValueError(f'{group}: wrong candidate')
        elif Path(result['submission']).name != 'baseline':
            raise ValueError(f'{group}: expected baseline')
        if info.get('precision') != 'fp32':
            raise ValueError(f'{group}: expected FP32')
        loads = result['loads']
        if len(loads) != len(cases) or {r['load_id'] for r in loads} != set(cases):
            raise ValueError(f'{group}: wrong workloads')
        for row in loads:
            case = cases[row['load_id']]
            for key in ('batch_size', 'prefix_tokens', 'new_tokens'):
                if row[key] != int(case[key]):
                    raise ValueError(f'{group}: wrong {key}')
            if len(row['runs']) != 5 or len(row['warmups']) != 3:
                raise ValueError(f'{group}: wrong measurement count')
            for run in row['runs']:
                total = int(case['batch_size']) * int(case['new_tokens'])
                if run['same'] != total or run['total'] != total:
                    raise ValueError(f'{group}: generation mismatch')
                if not math.isfinite(run['time_s']) or run['time_s'] <= 0:
                    raise ValueError(f'{group}: invalid time')
                if group.startswith('B') and variant.startswith('compile-'):
                    record = run['compile']
                    if not record['available'] or any(record[k] != 0 for k in (
                            'new_backend_invocations', 'new_recompilation_events', 'new_graph_breaks')):
                        raise ValueError(f'{group}: compilation/graph break during measurement')
        results[group] = {r['load_id']: r for r in loads}
    rows = []
    for load_id in cases:
        means = {g: statistics.mean(r['time_s'] for r in results[g][load_id]['runs']) for g in GROUPS}
        rows.append({'load_id': load_id, 'process_means_s': means,
                     'B1_vs_A1_time_change_pct': 100 * (means['B1'] / means['A1'] - 1),
                     'B2_vs_A2_time_change_pct': 100 * (means['B2'] / means['A2'] - 1)})
    return {'status': 'accepted_artifacts', 'variant': variant, 'git_commit': commit, 'loads': rows,
            'note': 'Negative time change is faster. Process means stay separate; this does not prove repeatable speedup. Cold launch/compile cost is not measured here.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--precision-only', action='store_true')
    args = parser.parse_args()
    cases = {r['id']: r for r in read(Path(__file__).resolve().parents[1] / 'public_test_data/public_cases.json')['loads']}
    if args.precision_only:
        check_precision(args.run, cases)
        print('PASS: full FP32 generation and public references')
    else:
        result = summarize(args.run, cases)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        (args.run / 'summary.json').write_text(text + '\n', encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
