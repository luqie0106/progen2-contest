#!/usr/bin/env python3
"""Synthetic Chrome traces only; not real CPU/DCU capture acceptance."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import contextlib
import io

from timeline_report import analyze_trace, intervals_union, write_report
from memory_traffic import GROUPS, configuration
from run_timeline import summarize


def event(category, name, start, duration, corr=None, device=None):
    args = {}
    if corr is not None:
        args['correlation'] = corr
    if device is not None:
        args['device'] = device
    return dict(ph='X', cat=category, name=name, ts=start, dur=duration,
                pid=100 if category == 'cuda_runtime' else 0, tid=1, args=args)


class TimelineChecks(unittest.TestCase):
    def analyze(self, events):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.json'
            path.write_text(json.dumps({'traceEvents': events}))
            return analyze_trace(path)

    def test_overlap_union_and_gaps_include_copies_exclude_annotations(self):
        report = self.analyze([
            event('kernel', 'one', 10, 10, 1, 0),
            event('kernel', 'two', 15, 10, 2, 0),
            event('gpu_memcpy', 'copy', 30, 5, 3, 0),
            event('kernel', 'three', 40, 5, None, 0),
            event('gpu_user_annotation', 'module annotation', 0, 10000, None, 0),
            event('cpu_op', 'nested operator', 0, 10000),
            event('cuda_runtime', 'hipLaunchKernel', 5, 2, 1),
            event('cuda_runtime', 'hipLaunchKernel', 9, 2, 2),
            event('cuda_runtime', 'hipLaunchKernel', 10, 2, 2),
        ])
        device = report['devices'][0]
        self.assertEqual(device['activity_span_us'], 35)
        self.assertEqual(device['activity_union_us'], 25)
        self.assertEqual(device['internal_gap_us'], 10)
        self.assertEqual(device['copies_or_memsets'], 1)
        self.assertEqual(report['kernel_count'], 3)
        self.assertEqual(report['runtime_thread_union_us']['(100, 1)'], 5)
        self.assertEqual(report['correlation']['unique'], 1)
        self.assertEqual(report['correlation']['ambiguous'], 1)
        self.assertEqual(report['correlation']['missing'], 1)
        self.assertEqual(report['kernel_start_minus_launch_start']['mean_us'], 5)

    def test_signed_delays_not_clamped_and_nonlaunch_not_guessed(self):
        report = self.analyze([
            event('cuda_runtime', 'hipLaunchKernel', 5, 3, 1),
            event('cuda_runtime', 'hipDeviceSynchronize', 6, 3, 2),
            event('kernel', 'one', 4, 4, 1, 0),
            event('kernel', 'two', 15, 5, 2, 0)])
        self.assertEqual(report['correlation']['negative_start_delay'], 1)
        self.assertEqual(report['kernel_start_minus_launch_start']['mean_us'], -1)
        self.assertEqual(report['kernel_start_minus_launch_end']['mean_us'], -4)
        self.assertEqual(report['correlation']['non_launch'], 1)

    def test_devices_are_separate_and_kernel_names_stay_exact(self):
        report = self.analyze([event('kernel', 'exact <float> kernel', 10, 5, None, 0),
                               event('kernel', 'other', 100, 5, None, 1)])
        self.assertEqual(len(report['devices']), 2)
        self.assertTrue(all(d['internal_gap_us'] == 0 for d in report['devices']))
        self.assertEqual(report['kernels'][0]['name'], 'exact <float> kernel')

    def test_missing_device_capture_and_malformed_timestamps(self):
        report = self.analyze([event('cuda_runtime', 'hipLaunchKernel', 5, 3, 1)])
        self.assertEqual(report['status'], 'unavailable')
        self.assertIsNone(report['correlation_coverage'])
        with self.assertRaises(ValueError):
            self.analyze([event('kernel', 'bad', 5, -1, 1, 0)])

    def test_file_reports_and_interval_edges(self):
        self.assertEqual(intervals_union([(5, 9), (1, 3), (3, 5), (12, 14)]), [[1, 9], [12, 14]])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'trace.json'
            path.write_text(json.dumps({'traceEvents': [event('kernel', 'one', 10, 5, None, 0)]}))
            result = write_report(path, root / 'reports')
            self.assertEqual(result['status'], 'recorded')
            self.assertNotIn('kernels', result)
            with (root / 'reports/kernels.csv').open() as stream:
                self.assertEqual(list(csv.DictReader(stream))[0]['name'], 'one')

    def test_four_group_saved_profiles_and_compile_rejection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            load = 'load1_b1_l32_g256'
            (root / 'configuration.json').write_text(json.dumps(dict(groups=list(GROUPS), loads=[load], tokens=8)))
            (root / 'commit.txt').write_text('fixture')
            for group in GROUPS:
                directory = root / f'{group}-{load}' / 'fixture'
                directory.mkdir(parents=True)
                settings = configuration(group)
                model = dict(precision='fp32', team_name='starter_fp32_baseline')
                if group != 'baseline':
                    model.update(attention_backend=settings['attention_backend'], qkv_layout='native',
                                 compile_settings=dict(scope=settings['compile_scope'], mode='default', dynamic='auto'),
                                 patched_attention_modules=27 if group in ('sdpa', 'combined') else 0,
                                 compiled_targets=['mlp.forward']*(27 if group in ('compile', 'combined') else 0))
                consistency = dict(same=8, total=8, consistency_rate=1.0)
                meta = dict(status='completed', git_commit='fixture', submission=settings['submission'],
                            solution_metadata=model,
                            options=dict(module_scopes=False, trace=True, activities='cpu+cuda',
                                         measure_unprofiled=True, profile_tokens=8),
                            loads=[dict(id=load, **consistency, unprofiled_consistency=consistency,
                                        compile_calls=[dict(phase='profiled', available=group!='baseline',
                                                            new_backend_invocations=0)],
                                        unprofiled_wall_time_s=.2, profiled_wall_time_s=.3,
                                        phase_times_s={'generate': .3})])
                (directory / 'metadata.json').write_text(json.dumps(meta))
                (directory / f'{load}.trace.json').write_text(json.dumps({'traceEvents': [
                    event('cuda_runtime', 'hipLaunchKernel', 5, 2, 1),
                    event('kernel', 'fixture', 10, 5, 1, 0)]}))
            with contextlib.redirect_stdout(io.StringIO()):
                result = summarize(root)
            self.assertEqual(len(result['records']), 4)
            self.assertFalse(result['counter_collection'])
            path = root / f'combined-{load}/fixture/metadata.json'
            meta = json.loads(path.read_text())
            meta['loads'][0]['compile_calls'][0]['new_backend_invocations'] = 1
            path.write_text(json.dumps(meta))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Compilation'):
                summarize(root)


if __name__ == '__main__':
    unittest.main()
