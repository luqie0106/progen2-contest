#!/usr/bin/env python3
"""Four-group short Kineto traces using the existing Profiler, without HW counters."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from memory_traffic import GROUPS, configuration
from run_compile_stage import run_stage
from run_storage import create_run_dir, set_run_permissions
from timeline_report import write_report
from write_compile_manifest import main as write_manifest

ROOT = Path(__file__).resolve().parents[1]


def summarize(root):
    config = json.loads((root / 'configuration.json').read_text())
    commit = (root / 'commit.txt').read_text().strip()
    records = []
    for group in config['groups']:
        for load in config['loads']:
            label = f'{group}-{load}'
            paths = list((root / label).glob('*/metadata.json'))
            if len(paths) != 1:
                raise ValueError(f'Expected exactly one profile for {label}')
            meta = json.loads(paths[0].read_text())
            options = meta['options']
            if (meta['status'] != 'completed' or meta['git_commit'] != commit
                    or options['module_scopes'] or not options['trace']
                    or options['activities'] != 'cpu+cuda' or not options['measure_unprofiled']
                    or options['profile_tokens'] != config['tokens']):
                raise ValueError(f'Wrong profile options/status: {label}')
            if len(meta['loads']) != 1 or meta['loads'][0]['id'] != load:
                raise ValueError(f'Unexpected profile loads: {label}')
            row = meta['loads'][0]
            for result in (row, row['unprofiled_consistency']):
                if result['same'] != result['total'] or result['consistency_rate'] != 1.0:
                    raise ValueError(f'Output mismatch: {label}')
            model = meta['solution_metadata']
            expected = configuration(group)
            if model['precision'] != 'fp32' or Path(meta['submission']).name != expected['submission']:
                raise ValueError(f'Wrong model: {label}')
            if group == 'baseline':
                if model['team_name'] != 'starter_fp32_baseline':
                    raise ValueError(f'Wrong baseline: {label}')
            elif (model['attention_backend'] != expected['attention_backend']
                  or model['qkv_layout'] != 'native'
                  or model['compile_settings'] != dict(scope=expected['compile_scope'], mode='default', dynamic='auto')
                  or model['patched_attention_modules'] != (27 if group in ('sdpa', 'combined') else 0)
                  or len(model['compiled_targets']) != (27 if group in ('compile', 'combined') else 0)):
                raise ValueError(f'Wrong ablation: {label}')
            calls = [call for call in row['compile_calls'] if call['phase'] == 'profiled']
            if len(calls) != 1:
                raise ValueError(f'Missing captured call: {label}')
            if group != 'baseline' and (not calls[0]['available'] or calls[0]['new_backend_invocations'] != 0):
                raise ValueError(f'Compilation or missing compile evidence during trace: {label}')
            report = write_report(paths[0].parent / f'{load}.trace.json', root / 'reports' / label)
            if report['status'] != 'recorded':
                raise ValueError(f'No kernel events in trace: {label}')
            report.update(group=group, load_id=load, profile_dir=str(paths[0].parent.relative_to(root)),
                          unprofiled_wall_s=row['unprofiled_wall_time_s'],
                          profiled_wall_s=row['profiled_wall_time_s'], same=row['same'], total=row['total'],
                          phase_times_s=row['phase_times_s'])
            records.append(report)
            print(f"{group} {load}: unprofiled={report['unprofiled_wall_s']:.6f}s; "
                  f"profiled={report['profiled_wall_s']:.6f}s; kernels={report['kernel_count']}; "
                  f"unique correlation={report['correlation_coverage']:.2%}")
            for device in report['devices']:
                print(f"  device {device['device']}: activity union={device['activity_union_us']/1000:.3f}ms; "
                      f"internal gaps={device['internal_gap_us']/1000:.3f}ms; "
                      f"max gap={device['gaps']['max_us'] or 0:.3f}us")
    result = dict(purpose='short_window_timeline_not_benchmark', counter_collection=False,
                  records=records, limits=['Single unprofiled call is a short-window diagnostic, not a Benchmark.',
                                          'Prefill plus early decode; no independent decode attribution.',
                                          'Trace instrumentation affects CPU scheduling and device gaps.'])
    (root / 'timeline-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def collect(args):
    root = create_run_dir(ROOT / 'data/timelines', ROOT)
    config = dict(groups=args.group or list(GROUPS), loads=args.load or ['load1_b1_l32_g256'],
                  tokens=args.tokens, trace=True, counter_collection=False,
                  load_history='independent process per group and load',
                  warmup='existing Profiler warmup, then one unprofiled reference call')
    print(f'Run root: {root}', flush=True)
    (root / 'configuration.json').write_text(json.dumps(config, indent=2) + '\n')
    (root / 'configuration.txt').write_text(json.dumps(config, sort_keys=True) + '\n')
    (root / 'commit.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True))
    (root / 'git-status.txt').write_text(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT, text=True))
    previous = dict(os.environ)
    status = 'failed'
    try:
        for group in config['groups']:
            settings = configuration(group)
            for load in config['loads']:
                label = f'{group}-{load}'
                os.environ.update(PROGEN_ATTENTION_BACKEND=settings['attention_backend'],
                                  PROGEN_QKV_LAYOUT='native', PROGEN_COMPILE_SCOPE=settings['compile_scope'],
                                  PROGEN_COMPILE_MODE='default', PROGEN_COMPILE_DYNAMIC='auto',
                                  PROGEN_COMPILE_REPORT=str(root / f'{label}-backend.json'),
                                  TORCH_LOGS='graph_breaks,recompiles',
                                  TORCHINDUCTOR_CACHE_DIR=str(root / 'cache' / label / 'inductor'),
                                  TRITON_CACHE_DIR=str(root / 'cache' / label / 'triton'))
                command = [sys.executable, str(ROOT / 'tools/profile_inference.py'),
                           '--submission', settings['submission'], '--load', load,
                           '--profile-tokens', str(args.tokens), '--activities', 'cpu+cuda',
                           '--no-module-scopes', '--measure-unprofiled', '--trace',
                           '--output-root', str(root / label)]
                if run_stage(root, label, command) != 0:
                    raise RuntimeError(f'Timeline stage failed: {label}; see preserved logs')
        summarize(root)
        status = 'completed'
    finally:
        os.environ.clear()
        os.environ.update(previous)
        try:
            write_manifest([str(root), '--status', status, '--include-cache-source'])
        finally:
            set_run_permissions(root)
            print(f'Run {status}: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('collect')
    run.add_argument('--trace', action='store_true', required=True,
                     help='Explicit opt-in to Chrome trace export')
    run.add_argument('--group', action='append', choices=GROUPS)
    run.add_argument('--load', action='append', choices=('load1_b1_l32_g256', 'load2_b8_l32_g256'))
    run.add_argument('--tokens', type=int, default=8)
    report = sub.add_parser('summarize')
    report.add_argument('run_root', type=Path)
    args = parser.parse_args()
    if args.action == 'summarize':
        summarize(args.run_root.resolve(strict=True))
    else:
        if not 1 <= args.tokens <= 256:
            parser.error('tokens must be 1..256')
        for values in (args.group, args.load):
            if len(values or []) != len(set(values or [])):
                parser.error('Do not repeat groups or loads')
        collect(args)


if __name__ == '__main__':
    main()
