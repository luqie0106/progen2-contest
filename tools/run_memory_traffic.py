#!/usr/bin/env python3
"""Manual four-group ROCProfiler v1 collection; no SSH or automatic retries."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from memory_traffic import GROUPS, configuration, counter_names, summarize_csv
from run_compile_stage import run_stage
from run_storage import create_run_dir, set_run_permissions
from write_compile_manifest import main as write_manifest

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def summarize_run(root):
    config = json.loads((root / 'configuration.json').read_text())
    records = []
    commit = (root / 'commit.txt').read_text().strip()
    for group in config['groups']:
        for load in config['loads']:
            for kind in ('read', 'write'):
                folder = root / f'{group}-{load}-{kind}'
                result = json.loads((folder / 'result.json').read_text())
                if (result['status'] != 'completed' or result['group'] != group
                        or result['configuration'] != configuration(group)
                        or result['load_id'] != load or result['tokens'] != config['tokens']
                        or result['warmup'] != config['warmup']
                        or result['environment']['git_commit'] != commit):
                    raise ValueError(f'Incomplete or mismatched result: {folder}')
                if result['same'] != result['total'] or result['consistency_rate'] != 1.0:
                    raise ValueError(f'Inconsistent output: {folder}')
                meta = result['solution_metadata']
                if meta['precision'] != 'fp32':
                    raise ValueError(f'Non-FP32 model: {folder}')
                if group == 'baseline':
                    if meta['team_name'] != 'starter_fp32_baseline':
                        raise ValueError(f'Wrong baseline: {folder}')
                else:
                    expected = configuration(group)
                    if (meta['attention_backend'] != expected['attention_backend']
                            or meta['qkv_layout'] != 'native'
                            or meta['compile_settings'] != dict(scope=expected['compile_scope'], mode='default', dynamic='auto')
                            or meta['patched_attention_modules'] != (27 if group in ('sdpa', 'combined') else 0)
                            or len(meta['compiled_targets']) != (27 if group in ('compile', 'combined') else 0)):
                        raise ValueError(f'Wrong model ablation configuration: {folder}')
                if result['capture_switches'] != [dict(enabled=False, status=0),
                                                  dict(enabled=True, status=0),
                                                  dict(enabled=False, status=0)]:
                    raise ValueError(f'Unverified capture switches: {folder}')
                call = result['call']
                if group != 'baseline' and (not call['available'] or call['new_backend_invocations'] != 0):
                    raise ValueError(f'Missing compile evidence or compilation inside window: {folder}')
                report = summarize_csv(folder / 'counters.csv', kind)
                report.update(group=group, load_id=load, same=result['same'], total=result['total'])
                write_json(folder / 'invalid-counters.json', report['invalid_dispatches'])
                # Full Kernel names stay in files; do not join rows from independent passes.
                with (folder / 'kernels.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=('kernel', 'calls', 'bytes', 'known_bytes',
                                                               'valid_calls', 'invalid_calls', 'counter_duration_ns'))
                    writer.writeheader()
                    writer.writerows(report.pop('kernels'))
                records.append(report)
                amount = (f"{report['bytes']/1024**2:.3f} MiB" if report['bytes'] is not None
                          else f"n/a (partial; known subtotal={report['known_bytes']/1024**2:.3f} MiB*)")
                print(f"{group} {load} {kind}: {amount}; {report['kernel_dispatches']} kernels; "
                      f"invalid={report['invalid_kernel_dispatches']}; same={result['same']}/{result['total']}")
    if len({row['gpu_id'] for row in records}) != 1:
        raise ValueError('Different GPU IDs across counter passes')
    for load in config['loads']:
        for kind in ('read', 'write'):
            amounts = {row['group']: row['bytes'] for row in records
                       if row['load_id'] == load and row['direction'] == kind}
            for target, reference in (('sdpa', 'baseline'), ('compile', 'baseline'),
                                      ('combined', 'sdpa'), ('combined', 'compile')):
                if target in amounts and reference in amounts:
                    if amounts[target] is None or amounts[reference] is None:
                        print(f'{load} {kind}: {target}/{reference} traffic change=n/a (partial counters)')
                        continue
                    print(f'{load} {kind}: {target}/{reference} traffic change='
                          f'{100*(amounts[target]/amounts[reference]-1):+.2f}%')
    write_json(root / 'traffic-summary.json', dict(
        purpose='short_window_counter_diagnostic_not_benchmark', records=records,
        status='partial' if any(row['status'] == 'partial' for row in records) else 'complete',
        limits=['Prefill plus early decode; not isolated decode or full generation.',
                'Read/write passes are separate executions; never join by dispatch index.',
                'Counter instrumentation perturbs scheduling; no throughput/bandwidth claim.',
                'Counts cover captured kernels, not DMA/memcpy or all process traffic.',
                'Partial totals are unknown. Known subtotals are not substituted for total bytes; '
                'dispatch/duration coverage is not byte coverage.']))
    return records


def collect(args):
    profiler = args.rocprof.resolve(strict=True)
    tool_validation = args.tool_validation.resolve(strict=True)
    window_validation = args.window_validation.resolve(strict=True)
    # Use explicitly selected saved evidence, never a most-recent-directory lookup.
    raw_reads = list(tool_validation.glob('dcu-traffic-raw.*/read.csv'))
    if len(raw_reads) != 1:
        raise ValueError('Expected one raw-counter validation in --tool-validation')
    summarize_csv(raw_reads[0], 'read')
    summarize_csv(raw_reads[0].with_name('write.csv'), 'write')
    with (window_validation / 'window.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or 'CUDAFunctorOnSelf_add' not in rows[0]['KernelName'] or float(rows[0]['SQ_WAVES']) <= 0:
        raise ValueError('Selected window validation did not capture only the add kernel')
    root = create_run_dir(ROOT / 'data/memory-traffic', ROOT)
    print(f'Run root: {root}', flush=True)
    config = dict(groups=args.group or list(GROUPS), loads=args.load or ['load1_b1_l32_g256'],
                  tokens=args.tokens, warmup=args.warmup, passes=['read', 'write'],
                  groups_configuration={g: configuration(g) for g in args.group or GROUPS},
                  counter_instances=32, rocprof=str(profiler),
                  rocprof_sha256=hashlib.sha256(profiler.read_bytes()).hexdigest(),
                  tool_validation=str(tool_validation), window_validation=str(window_validation))
    write_json(root / 'configuration.json', config)
    (root / 'configuration.txt').write_text(json.dumps(config, sort_keys=True) + '\n')
    (root / 'commit.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True))
    (root / 'git-status.txt').write_text(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT, text=True))
    status = 'failed'
    previous_environment = dict(os.environ)
    try:
        # Keep the small validation evidence with this run, including original definitions.
        shutil.copytree(tool_validation, root / 'validation/tool')
        shutil.copytree(window_validation, root / 'validation/window')
        # Snapshot the definitions in use at capture time as well.
        definitions = profiler.parent.parent / 'lib/rocprofiler/metrics.xml'
        shutil.copyfile(definitions, root / 'active-metrics.xml')
        for kind in ('read', 'write'):
            (root / f'{kind}.txt').write_text('pmc: ' + ' '.join(counter_names(kind)) + '\n')
        for group in config['groups']:
            settings = configuration(group)
            for load in config['loads']:
                for kind in config['passes']:
                    label = f'{group}-{load}-{kind}'
                    folder = root / label
                    folder.mkdir()
                    os.environ.update(PROGEN_ATTENTION_BACKEND=settings['attention_backend'],
                                      PROGEN_QKV_LAYOUT='native', PROGEN_COMPILE_SCOPE=settings['compile_scope'],
                                      PROGEN_COMPILE_MODE='default', PROGEN_COMPILE_DYNAMIC='auto',
                                      PROGEN_COMPILE_REPORT=str(folder / 'compile-backend.json'),
                                      TORCH_LOGS='graph_breaks,recompiles',
                                      TORCHINDUCTOR_CACHE_DIR=str(root / 'cache' / label / 'inductor'),
                                      TRITON_CACHE_DIR=str(root / 'cache' / label / 'triton'))
                    command = [str(profiler), '-i', str(root / f'{kind}.txt'),
                               '-o', str(folder / 'counters.csv'), '-d', str(folder / 'raw-data'),
                               '--timestamp', 'on', sys.executable, str(ROOT / 'tools/collect_memory_traffic.py'),
                               '--group', group, '--load', load, '--tokens', str(args.tokens),
                               '--warmup', str(args.warmup), '--output', str(folder / 'result.json')]
                    if run_stage(root, label, command) != 0:
                        raise RuntimeError(f'Counter stage failed: {label}; see preserved logs')
                    # Structural failures remain fatal; preserve relation anomalies as explicit partial data.
                    report = summarize_csv(folder / 'counters.csv', kind)
                    write_json(folder / 'invalid-counters.json', report['invalid_dispatches'])
                    if report['status'] == 'partial':
                        print(f"WARNING {label}: {report['invalid_kernel_dispatches']} invalid dispatches; "
                              'traffic total unavailable; continuing independent stages.', flush=True)
        summarize_run(root)
        status = 'completed'
    finally:
        os.environ.clear()
        os.environ.update(previous_environment)
        try:
            write_manifest([str(root), '--status', status, '--include-cache-source'])
        finally:
            set_run_permissions(root)
            print(f'Run {status}: {root}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    run = sub.add_parser('collect')
    run.add_argument('--rocprof', type=Path, default=Path('/opt/dtk/rocprofiler/bin/rocprof'))
    run.add_argument('--tool-validation', type=Path, required=True)
    run.add_argument('--window-validation', type=Path, required=True)
    run.add_argument('--group', choices=GROUPS, action='append')
    run.add_argument('--load', choices=('load1_b1_l32_g256', 'load2_b8_l32_g256'), action='append')
    run.add_argument('--tokens', type=int, default=8)
    run.add_argument('--warmup', type=int, default=3)
    report = sub.add_parser('summarize')
    report.add_argument('run_root', type=Path)
    args = p.parse_args()
    if args.action == 'summarize':
        summarize_run(args.run_root.resolve(strict=True))
    else:
        if not 1 <= args.tokens <= 256 or args.warmup < 1:
            p.error('tokens must be 1..256; warmup must be positive')
        if len(args.group or []) != len(set(args.group or [])) or len(args.load or []) != len(set(args.load or [])):
            p.error('Do not repeat the same group or load')
        collect(args)


if __name__ == '__main__':
    main()
