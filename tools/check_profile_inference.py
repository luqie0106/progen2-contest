#!/usr/bin/env python3
"""Dependency-free orchestration tests; does not validate DCU/Kineto capture.

Run: python tools/check_profile_inference.py
"""
import csv
from contextlib import nullcontext
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import profile_inference as subject
from check_profile_accounting import check_run


class FakeProfiler:
    def __init__(self, fail=None):
        self.fail = fail
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True
        if self.fail == 'stop':
            raise RuntimeError('collect failed')

    def key_averages(self):
        if self.fail == 'averages':
            raise RuntimeError('averages failed')
        return [NS(key='aten::mm', count=2, self_cpu_time_total=10, cpu_time_total=20,
                   self_device_time_total=30, device_time_total=30)]

    def events(self):
        return [NS(key='real_kernel', device_type='DeviceType.CUDA',
                   time_range=NS(elapsed_us=lambda: 30))]

    def export_chrome_trace(self, path):
        Path(path).write_text('{"traceEvents": []}')


class ProfileChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.metadata = {'loads': []}
        self.progress = subject.Progress(self.run, self.metadata)
        self.row = {'id': 'fixture', 'scope': 'short_window_diagnostic'}
        self.metadata['loads'].append(self.row)
        self.progress.row = self.row
        self.calls = []
        self.solution = NS(generate=self.generate, reset=lambda: self.calls.append('reset'))
        self.load = {'batch_size': 1, 'warmup_prefixes': ['warm'], 'prefixes': ['input'],
                     'reference_outputs': ['ACDE']}
        self.args = NS(module_scopes=False, measure_unprofiled=True, activities='cpu+cuda', trace=False,
                       module_report=False, module_sort='dcu_self', module_top=30,
                       module_expand=None, module_kernels=False)
        self.prof = FakeProfiler()
        self.addCleanup(patch.stopall)
        patch.object(subject.contest, 'synchronize', lambda *_: self.calls.append('sync')).start()
        patch('sys.stdout', new=io.StringIO()).start()
        patch('sys.stderr', new=io.StringIO()).start()

    def generate(self, prefixes, tokens):
        self.calls.append((prefixes, tokens))
        return ['ACDE'[:tokens]]

    def run_profile(self, tokens=2):
        subject.profile_load(self.solution, self.load, tokens, self.args, NS(), NS(), self.progress,
                             lambda **_: self.prof, lambda _: nullcontext(), ['CPU', 'CUDA'])

    def test_short_window_and_unprofiled_use_same_tokens(self):
        self.run_profile()
        self.assertEqual([c for c in self.calls if isinstance(c, tuple)],
                         [(['warm'], 2), (['input'], 2), (['input'], 2)])
        self.assertEqual(self.row['total'], 2)
        self.assertEqual(self.row['same'], 2)
        self.assertEqual(self.row['unprofiled_consistency']['same'], 2)
        self.assertEqual(self.row['device_activity_count'], 1)
        self.assertTrue(self.prof.stopped)
        self.assertTrue((self.run / 'fixture.csv').is_file())
        self.assertFalse((self.run / 'fixture.trace.json').exists())
        for phase in ('warmup', 'profiler_initialization', 'profiler_start', 'generate',
                      'dcu_synchronize', 'profiler_stop_and_collect', 'key_averages', 'csv_write'):
            self.assertIn(phase, self.row['phase_times_s'])

    def test_compile_calls_attribute_warmup_unprofiled_and_profiled(self):
        session = NS(events=[], call_context=None)
        session.observation = lambda: dict(backend_invocations=len(session.events), graph_breaks=0,
                                           compiler_entrypoints=1)
        saved_phases = []
        def save():
            saved_phases.append(len(session.events))
            if len(saved_phases) == 3:
                self.assertTrue(self.prof.stopped)
        session.save = save
        self.solution.compile_session = session
        def generate(prefixes, tokens):
            if session.call_context['phase'] != 'unprofiled':
                session.events.append(dict(is_recompile=False, duration_s=0.2))
            return ['ACDE'[:tokens]]
        self.solution.generate = generate
        self.run_profile()
        records = self.row['compile_calls']
        self.assertEqual([r['phase'] for r in records], ['warmup', 'unprofiled', 'profiled'])
        self.assertEqual([r['new_backend_invocations'] for r in records], [1, 0, 1])
        self.assertEqual([r['backend_event_range'] for r in records], [[0, 1], [1, 1], [1, 2]])
        self.assertIsNone(session.call_context)

    def test_full_reference_and_trace(self):
        self.args.trace = True
        self.run_profile(tokens=4)
        self.assertEqual(self.row['same'], 4)
        self.assertIn('chrome_trace_export', self.row['phase_times_s'])
        self.assertTrue((self.run / 'fixture.trace.json').is_file())

    def test_cpu_only_has_blank_device_columns(self):
        self.args.activities = 'cpu'
        self.args.measure_unprofiled = False
        self.run_profile()
        with (self.run / 'fixture.csv').open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row['self_device_us'], '')
        self.assertEqual(self.row['device_timing_status'], 'not_requested')
        self.assertNotIn('unprofiled_wall_time_s', self.row)

    def test_zero_device_time_is_explicit(self):
        self.prof.key_averages = lambda: [NS(key='op', count=1, self_cpu_time_total=50)]
        self.prof.events = lambda: []
        self.run_profile()
        self.assertEqual(self.row['device_timing_status'], 'missing_or_zero')
        self.assertEqual(self.row['device_activity_status'], 'unavailable')
        self.assertIn('WARNING', subject.sys.stderr.getvalue())

    def test_native_stop_failure_persists_phase(self):
        self.prof.fail = 'stop'
        with self.assertRaisesRegex(RuntimeError, 'collect failed'):
            self.run_profile()
        saved = json.loads((self.run / 'metadata.json').read_text())['loads'][0]
        self.assertEqual(saved['failed_phase'], 'profiler_stop_and_collect')
        self.assertFalse((self.run / 'fixture.csv').exists())

    def test_key_averages_failure_persists_phase(self):
        self.prof.fail = 'averages'
        with self.assertRaisesRegex(RuntimeError, 'averages failed'):
            self.run_profile()
        self.assertEqual(self.row['failed_phase'], 'key_averages')

    def test_generate_failure_stops_profiler_and_closes_hooks(self):
        closed = []
        self.args.module_scopes = True
        patch.object(subject, 'ModuleScopes', lambda *_: NS(handles=[1], labels={}, close=lambda: closed.append(True))).start()
        def fail(prefixes, tokens):
            if prefixes == ['input']:
                raise RuntimeError('generate failed')
            return ['AC']
        self.solution.generate = fail
        self.args.measure_unprofiled = False
        with self.assertRaisesRegex(RuntimeError, 'generate failed'):
            self.run_profile()
        self.assertTrue(self.prof.stopped)
        self.assertEqual(closed, [True])
        self.assertEqual(self.row['failed_phase'], 'generate')

    def test_cpu_duration_never_becomes_kernel_duration(self):
        stats = subject.write_device_events(self.run / 'devices.csv',
                    [NS(key='cpu_op', device_type='DeviceType.CPU',
                        time_range=NS(elapsed_us=lambda: 9999))])
        self.assertEqual(stats['device_activity_count'], 0)
        self.assertEqual(stats['device_activity_sum_us'], 0)

    def test_legacy_device_metric_names(self):
        subject.write_events(self.run / 'legacy.csv', [NS(key='old', count=1,
            self_cpu_time_total=5, cpu_time_total=5, self_cuda_time_total=7, cuda_time_total=8)])
        with (self.run / 'legacy.csv').open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(float(row['self_device_us']), 7)

    def test_launch_api_counts_exclude_graph_copy_annotations_and_device_events(self):
        events = [NS(key=name, count=count, device_type=kind) for name, count, kind in (
            ('hipLaunchKernel', 8, 'DeviceType.CPU'),
            ('hipExtModuleLaunchKernel', 3, 'DeviceType.CPU'),
            ('hipLaunchKernel', 2, 'DeviceType.CPU'),
            ('cudaLaunchKernel', 4, 'DeviceType.CPU'),
            ('hipGraphLaunch', 2, 'DeviceType.CPU'),
            ('cudaGraphLaunch', 1, 'DeviceType.CPU'),
            ('hipMemcpyWithStream', 20, 'DeviceType.CPU'),
            ('module::hipLaunchKernel', 30, 'DeviceType.CPU'),
            ('unrecognizedLaunchKernel', 40, 'DeviceType.CPU'),
            ('hipLaunchKernel', 100, 'DeviceType.CUDA'),
        )]
        counts = subject.count_launch_apis(events)
        self.assertEqual(counts['kernel_launch_api_count'], 17)
        self.assertEqual(counts['kernel_launch_api_counts'], {
            'cudaLaunchKernel': 4, 'hipExtModuleLaunchKernel': 3, 'hipLaunchKernel': 10})
        self.assertEqual(counts['graph_launch_api_count'], 3)
        self.assertEqual(counts['launch_api_status'], 'observed')

    def test_absent_launch_events_do_not_claim_zero_executed_kernels(self):
        counts = subject.count_launch_apis([])
        self.assertEqual(counts['kernel_launch_api_count'], 0)
        self.assertEqual(counts['launch_api_status'], 'not_observed')

    def test_launch_counts_saved_printed_and_reuse_key_averages_without_trace(self):
        launch = NS(key='hipLaunchKernel', count=9, device_type='DeviceType.CPU',
                    self_cpu_time_total=5, cpu_time_total=5)
        self.prof.key_averages = Mock(return_value=[launch])
        self.prof.events = Mock(return_value=[])
        self.run_profile()
        self.prof.key_averages.assert_called_once()
        self.prof.events.assert_called_once()
        saved = json.loads((self.run / 'metadata.json').read_text())['loads'][0]
        self.assertEqual(saved['kernel_launch_api_count'], 9)
        self.assertIn('Kernel launch API calls: 9', subject.sys.stdout.getvalue())
        self.assertFalse((self.run / 'fixture.trace.json').exists())

    def test_cpu_only_can_report_host_launch_calls_without_device_capture(self):
        self.args.activities = 'cpu'
        self.prof.key_averages = lambda: [NS(key='hipLaunchKernel', count=7,
            device_type='DeviceType.CPU', self_cpu_time_total=5, cpu_time_total=5)]
        self.prof.events = Mock(side_effect=AssertionError('device event access not required'))
        self.run_profile()
        self.assertEqual(self.row['kernel_launch_api_count'], 7)
        self.prof.events.assert_not_called()

    def test_phase_is_saved_before_work(self):
        with self.progress.phase('blocking_stage'):
            saved = json.loads((self.run / 'metadata.json').read_text())['loads'][0]
            self.assertEqual(saved['current_phase'], 'blocking_stage')
            self.assertIn('phase_started_utc', saved)

    def run_main(self, extra=(), supported=('CPU', 'CUDA')):
        cases = self.run / 'public_test_data'
        cases.mkdir()
        (cases / 'public_cases.json').write_text(json.dumps({'loads': [dict(self.load,
            id='fixture', prefix_tokens=1, new_tokens=4)]}))
        fake_profiler = NS(ProfilerActivity=NS(CPU='CPU', CUDA='CUDA'),
                           profile=lambda **_: self.prof, record_function=lambda _: nullcontext(),
                           supported_activities=lambda: set(supported), kineto_available=lambda: True)
        fake_torch = NS(device=lambda _: NS(type='cuda'),
                        cuda=NS(is_available=lambda: True, get_device_name=lambda _: 'mock DCU'),
                        version=NS(hip='mock'), __version__='mock', profiler=fake_profiler,
                        __config__=NS(show=lambda: 'mock build'), nn=NS(Module=type('Module', (), {})))
        fake_tokenizer = NS(Tokenizer=NS(from_file=lambda _: NS(encode=lambda _: NS(ids=[1]))))
        with patch.object(subject, 'ROOT', self.run), \
             patch.object(subject.contest, 'configure_runtime'), \
             patch.object(subject.contest, 'load_solution', return_value=self.solution), \
             patch.dict('sys.modules', {'torch': fake_torch, 'torch.profiler': fake_profiler,
                                        'tokenizers': fake_tokenizer}), \
             patch('sys.argv', ['profile_inference.py', '--output-root', str(self.run / 'profiles'), *extra]):
            subject.main()

    def test_main_short_window_persists_completed_csv(self):
        self.run_main(['--profile-tokens', '2', '--activities', 'cpu', '--no-module-scopes'])
        path = next((self.run / 'profiles').glob('*/metadata.json'))
        saved = json.loads(path.read_text())
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['loads'][0]['reference_comparison'], 'prefix_only')
        self.assertTrue((path.parent / 'fixture.csv').exists())

    def test_main_legacy_defaults(self):
        self.run_main()
        saved = json.loads(next((self.run / 'profiles').glob('*/metadata.json')).read_text())
        self.assertEqual(saved['options']['activities'], 'cpu+cuda')
        self.assertTrue(saved['options']['module_scopes'])
        self.assertEqual(saved['loads'][0]['scope'], 'full_generate')
        self.assertEqual(saved['loads'][0]['same'], 4)

    def test_unsupported_device_does_not_silently_fallback(self):
        with self.assertRaisesRegex(RuntimeError, 'No automatic fallback'):
            self.run_main(supported=('CPU',))
        saved = json.loads(next((self.run / 'profiles').glob('*/metadata.json')).read_text())
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['failed_phase'], 'profiler_capabilities')
        self.assertFalse(saved['loads'])

    def test_cpu_only_runs_without_device_profiler_support(self):
        self.run_main(['--activities', 'cpu', '--no-module-scopes'], supported=('CPU',))
        saved = json.loads(next((self.run / 'profiles').glob('*/metadata.json')).read_text())
        self.assertEqual(saved['status'], 'completed')

    def test_main_module_reports_keep_original_artifacts_and_reuse_events(self):
        # Actual interval/correlation math is covered in check_module_report.py.
        label = 'module::<root> [Model]'
        root = NS(name=label, key=label, id=1, device_type='DeviceType.CPU', is_async=False,
                  thread=1, cpu_parent=None, cpu_children=[], scope=7,
                  time_range=NS(start=0, end=10, elapsed_us=lambda: 10))
        op = NS(name='aten::mm', key='aten::mm', id=2, device_type='DeviceType.CPU', is_async=False,
                thread=1, cpu_parent=root, cpu_children=[], scope=0,
                time_range=NS(start=1, end=5, elapsed_us=lambda: 4))
        root.cpu_children.append(op)
        kernel = NS(name='kernel', key='kernel', device_type='DeviceType.CUDA',
                    time_range=NS(elapsed_us=lambda: 3))
        raw = NS(name=lambda: 'kernel', device_type=lambda: 'DeviceType.CUDA',
                 linked_correlation_id=lambda: 2, correlation_id=lambda: 100,
                 start_ns=lambda: 999000, duration_ns=lambda: 3000,
                 device_index=lambda: 0, device_resource_id=lambda: 0)
        self.prof.events = Mock(return_value=[root, op, kernel])
        self.prof.profiler = NS(kineto_results=NS(events=lambda: [raw]))
        patch.object(subject, 'ModuleScopes', lambda *_: NS(
            handles=[1], labels={label: ('<root>', 'Model')}, close=lambda: None)).start()
        self.run_main(['--profile-tokens', '2', '--module-report'])
        path = next((self.run / 'profiles').glob('*/metadata.json'))
        saved = json.loads(path.read_text())
        self.assertEqual(saved['loads'][0]['module_report']['dcu_status'], 'correlated')
        self.assertEqual(saved['loads'][0]['same'], 2)
        for suffix in ('.csv', '.device.csv', '.modules.csv', '.module_ops.csv',
                       '.summary.txt', '.tree.txt', '.hierarchy.csv'):
            self.assertTrue((path.parent / ('fixture' + suffix)).is_file())
        self.assertFalse((path.parent / 'fixture.trace.json').exists())
        self.prof.events.assert_called_once()
        self.assertTrue(check_run(path.parent)['passed'])
        # Detect an accidental duplicate/write error in a saved report.
        op_path = path.parent / 'fixture.module_ops.csv'
        op_path.write_text(op_path.read_text().replace('3.0,3.0', '3.0,6.0'))
        self.assertFalse(check_run(path.parent)['passed'])

    def test_module_report_requires_hooks(self):
        with patch('sys.argv', ['profile_inference.py', '--module-report', '--no-module-scopes']):
            with self.assertRaises(SystemExit) as error:
                subject.main()
        self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
