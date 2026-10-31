#!/usr/bin/env python3
"""Independent-process baseline/RoPE/SDPA/combined ablation and offline validation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from profile_inference import count_launch_apis
from run_storage import create_run_dir, set_run_permissions
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'baseline': 'baseline', 'rope': 'rope_cache',
          'sdpa': 'attention_core', 'combined': 'rope_sdpa'}
SHORT_LOAD = 'load2_b8_l32_g256'


def read_one(directory, filename):
    paths = list(directory.glob('*/' + filename))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {filename} in {directory}: {paths}')
    return paths[0], json.loads(paths[0].read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_identity(data, root, group):
    require(data['status'] == 'completed', f'Incomplete {group} result')
    require(data['git_commit'] == (root / 'commit.txt').read_text().strip(), 'Wrong commit')
    require(Path(data['submission']).name == GROUPS[group], f'Wrong submission: {group}')


def validate_combined_log(root, label, config):
    markers = [line.partition('=')[2] for line in (root / (label + '.log')).read_text().splitlines()
               if line.startswith('ROPE_SDPA_METADATA=')]
    require(len(markers) == 1, f'Missing/duplicate combined metadata: {label}')
    meta = json.loads(markers[0])
    require(meta['precision'] == 'fp32' and meta['qkv_layout'] == 'native', 'Wrong precision/layout')
    require(meta['attention_backend'] == config['backend'], 'Wrong SDPA backend')
    require(meta['rope_cached_modules'] == meta['patched_attention_modules'] == 27, 'Wrong module count')
    require(meta['rope_cache'] and meta['rope_prepared_in_init'], 'RoPE not prepared in init')
    require(meta['rope_max_positions'] == 1024 and meta['rope_table_count'] == 1
            and meta['rope_table_bytes'] == 196608, 'Wrong medium RoPE table')
    return meta


def validate_profile(root, group, config):
    label = 'short-' + group
    path, data = read_one(root / label, 'metadata.json')
    validate_identity(data, root, group)
    options = data['options']
    require(options['activities'] == 'cpu+cuda' and not options['module_scopes']
            and options['trace'] and options['measure_unprofiled']
            and options['profile_tokens'] == 8, f'Wrong short-window options: {group}')
    require(len(data['loads']) == 1 and data['loads'][0]['id'] == SHORT_LOAD, 'Wrong short load')
    row = data['loads'][0]
    for result in (row, row['unprofiled_consistency']):
        require(result['same'] == result['total'] == 64 and result['consistency_rate'] == 1.,
                f'Short-window output mismatch: {group}')
    trace = json.loads((path.parent / (SHORT_LOAD + '.trace.json')).read_text())['traceEvents']
    kernels = sum(event.get('cat') == 'kernel' for event in trace)
    require(kernels > 0, f'No captured kernels: {group}')
    runtime = Counter(event['name'] for event in trace
                      if event.get('cat') in ('cuda_runtime', 'hip_runtime') and event.get('ph') == 'X')
    counts = count_launch_apis([SimpleNamespace(key=name, count=count, device_type='CPU')
                               for name, count in runtime.items()])
    require(counts['kernel_launch_api_count'] == row['kernel_launch_api_count'],
            f'Trace/metadata launch count mismatch: {group}')
    result = dict(group=group, same=64, total=64, kernel_activities=kernels,
                  kernel_launch_api_count=row['kernel_launch_api_count'],
                  kernel_launch_api_counts=counts['kernel_launch_api_counts'],
                  memcpy=dict(Counter(event['name'] for event in trace if event.get('cat') == 'gpu_memcpy')),
                  unprofiled_wall_s=row['unprofiled_wall_time_s'],
                  profiled_wall_s=row['profiled_wall_time_s'])
    if group == 'combined':
        result['solution_metadata'] = validate_combined_log(root, label, config)
    return result


def validate_benchmark(root, label, group, config):
    _, data = read_one(root / label, 'result.json')
    validate_identity(data, root, group)
    require(data['warmup_per_load'] == 3 and data['repeat_per_load'] == 5, 'Wrong repeats/warmups')
    cases = {load['id']: load for load in json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']}
    require(len(data['loads']) == len(cases) and {load['load_id'] for load in data['loads']} == set(cases),
            f'Missing/duplicate full loads: {label}')
    result = {}
    for load in data['loads']:
        case = cases[load['load_id']]
        runs = load['runs']
        require(len(runs) == 5 and [r['iteration'] for r in runs] == list(range(1, 6)), 'Wrong iterations')
        for run in runs:
            require(run['same'] == run['total'] == case['batch_size'] * case['new_tokens']
                    and run['consistency_rate'] == 1. and run['exact_match'],
                    f'Full-generation mismatch: {label}/{load["load_id"]}')
            require(run['time_s'] > 0, 'Invalid time')
        times = [r['time_s'] for r in runs]
        result[load['load_id']] = dict(times_s=times, median_s=median(times), min_s=min(times), max_s=max(times))
    if group == 'combined':
        validate_combined_log(root, label, config)
    return result


def summarize(root):
    config = json.loads((root / 'configuration.json').read_text())
    result = dict(short=[], benchmarks={}, limits=[
        'Short windows include prefill and profiler perturbation; not full Benchmark.',
        'Host launch calls are distinct from device kernel activities; copies are not kernels.',
        'Numerical checks do not replace full-generation character consistency.',
        'No compile, precision change or KV-storage optimization in these four groups.'])
    if config['phase'] in ('short', 'all'):
        for group in GROUPS:
            row = validate_profile(root, group, config)
            result['short'].append(row)
            print(f'{group}: short 64/64, launches={row["kernel_launch_api_count"]}, '
                  f'kernels={row["kernel_activities"]}, memcpy={row["memcpy"]}')
    if config['phase'] in ('benchmark', 'all'):
        for round in range(1, config['rounds'] + 1):
            for group in GROUPS:
                label = f'round{round}-{group}'
                result['benchmarks'][label] = validate_benchmark(root, label, group, config)
                print(label, {load: values['median_s'] for load, values in result['benchmarks'][label].items()})
    result['status'] = 'passed'
    (root / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def run(root, label, command, env):
    print(f'BEGIN {label}', flush=True)
    with (root / (label + '.log')).open('w') as log:
        log.write('command=' + json.dumps(command) + '\n')
        log.flush()
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
    require(code == 0, f'{label} failed ({code}); preserved log: {root / (label + ".log")}')
    print(f'END {label}', flush=True)


def write_manifest(root, status):
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and not path.is_symlink() and path != root / 'manifest.json':
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            files.append(dict(path=str(path.relative_to(root)), size=path.stat().st_size, sha256=digest.hexdigest()))
    (root / 'manifest.json').write_text(json.dumps(dict(status=status, files=files,
        limits='Hashes describe saved files; do not certify model correctness or attribution.'), indent=2) + '\n')


def collect(args):
    require(args.phase == 'benchmark' or args.trace, 'Short-window collection requires explicit --trace')
    root = create_run_dir(ROOT / 'data/rope-sdpa', ROOT)
    print(f'Run root: {root}', flush=True)
    config = dict(phase=args.phase, rounds=args.rounds, backend=args.backend, layout='native',
                  groups=GROUPS, profile_tokens=8, short_load=SHORT_LOAD, warmup=3, repeat=5,
                  order='forward round 1, reverse round 2', compile=False, precision='fp32')
    (root / 'configuration.json').write_text(json.dumps(config, indent=2) + '\n')
    (root / 'commit.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True))
    (root / 'git-status.txt').write_text(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT, text=True))
    status = 'failed'
    try:
        env = dict(os.environ, PROGEN_QKV_LAYOUT='native')
        backend = args.backend.split('-', 1)[1]
        for script in ('check_rope_cache.py', 'check_attention_core.py', 'check_rope_sdpa.py'):
            command = [sys.executable, str(ROOT / 'tools' / script), '--device', 'cuda:0']
            if script != 'check_rope_cache.py':
                command += ['--backend', backend]
            run(root, Path(script).stem, command, env)
        if args.phase in ('short', 'all'):
            for group, submission in GROUPS.items():
                label = 'short-' + group
                group_env = dict(env, PROGEN_ATTENTION_BACKEND=args.backend if group in ('sdpa', 'combined') else 'original')
                run(root, label, [sys.executable, str(ROOT / 'tools/profile_inference.py'),
                    '--submission', submission, '--load', SHORT_LOAD, '--profile-tokens', '8',
                    '--activities', 'cpu+cuda', '--no-module-scopes', '--measure-unprofiled',
                    '--trace', '--output-root', str(root / label)], group_env)
                validate_profile(root, group, config)
        if args.phase in ('benchmark', 'all'):
            for round in range(1, args.rounds + 1):
                groups = list(GROUPS) if round == 1 else list(reversed(GROUPS))
                for group in groups:
                    label = f'round{round}-{group}'
                    group_env = dict(env, PROGEN_ATTENTION_BACKEND=args.backend if group in ('sdpa', 'combined') else 'original')
                    run(root, label, [sys.executable, str(ROOT / 'tools/benchmark_inference.py'),
                        '--submission', GROUPS[group], '--warmup', '3', '--repeat', '5',
                        '--output-root', str(root / label)], group_env)
                    validate_benchmark(root, label, group, config)
        summarize(root)
        status = 'completed'
    finally:
        try:
            write_manifest(root, status)
        finally:
            set_run_permissions(root)
            print(f'Run {status}: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    collect_parser = actions.add_parser('collect')
    collect_parser.add_argument('--phase', choices=('short', 'benchmark', 'all'), default='short')
    collect_parser.add_argument('--trace', action='store_true')
    collect_parser.add_argument('--backend', choices=('sdpa-auto', 'sdpa-math', 'sdpa-flash'), default='sdpa-auto')
    collect_parser.add_argument('--rounds', type=int, choices=(1, 2), default=2)
    offline = actions.add_parser('summarize')
    offline.add_argument('run_root', type=Path)
    args = parser.parse_args()
    if args.action == 'collect':
        collect(args)
    else:
        summarize(args.run_root.resolve())


if __name__ == '__main__':
    main()
