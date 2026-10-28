#!/usr/bin/env python3
"""Synthetic evidence-export tests; no hardware claim."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_module_report import fixture, event, raw, LABELS
from diagnose_profiler_links import diagnose
from module_report import build_module_report


class EvidenceChecks(unittest.TestCase):
    def test_colliding_cpu_candidates_and_raw_links_are_saved_without_reassignment(self):
        events, devices = fixture()
        extra = event('hipLaunchKernel', 23, 24, events[3], correlation=4)
        events.append(extra)
        frontend = raw(0, 8, correlation=4, name='aten::mm')
        frontend.device_type = lambda: 'DeviceType.CPU'
        runtime = raw(100, 1, correlation=4, name='hipLaunchKernel')
        runtime.device_type = lambda: 'DeviceType.CPU'
        records = [frontend, runtime, *devices, devices[0]]
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            run = Path(directory)
            evidence = diagnose(run, 'fixture', events, LABELS, records)
            _, _, report = build_module_report(events, LABELS, records)
            self.assertEqual(evidence['ambiguous_device_events'], 1)
            self.assertEqual(evidence['ambiguous_duration_us'], 7)
            self.assertEqual(evidence['colliding_cpu_ids'], 1)
            self.assertEqual(report['event_counts']['ambiguous_cpu_links'], 1)
            with (run / 'fixture.ambiguous_cpu.csv').open() as handle:
                candidates = list(csv.DictReader(handle))
            self.assertEqual({r['name'] for r in candidates}, {'aten::mm', 'hipLaunchKernel'})
            self.assertTrue(all(r['module_path'] == 'attn.qkv_proj' for r in candidates))
            with (run / 'fixture.ambiguous_raw_cpu.csv').open() as handle:
                candidates = list(csv.DictReader(handle))
            self.assertEqual({r['linked_correlation_id'] for r in candidates}, {'0', '100'})
            self.assertIs(extra.cpu_parent, events[3])

    def test_raw_kineto_absence_is_explicit(self):
        with TemporaryDirectory() as directory:
            result = diagnose(Path(directory), 'fixture', [], {}, None)
        self.assertEqual(result['status'], 'unavailable')

    def test_frontend_namespace_resolves_collision_without_preferring_aten_names(self):
        events, devices = fixture()
        events[3].name = events[3].key = 'custom::opaque'
        runtime_event = event('aten::mm', 80, 81, events[0], correlation=4)
        events.append(runtime_event)
        frontend = raw(0, 8, correlation=4, name='custom::opaque')
        frontend.device_type = lambda: 'DeviceType.CPU'
        frontend.start_thread_id = lambda: 1
        runtime = raw(100, 1, correlation=4, name='aten::mm')
        runtime.device_type = lambda: 'DeviceType.CPU'
        runtime.start_thread_id = lambda: 1
        modules, operators, result = build_module_report(events, LABELS, [frontend, runtime, devices[0]])
        modules = {row['module_path']: row for row in modules}
        self.assertEqual(result['cpu_link_policy'], 'kineto_frontend_linked_id_zero')
        self.assertEqual(result['dcu_status'], 'correlated')
        self.assertEqual(result['event_counts']['namespace_resolved_device_events'], 1)
        self.assertEqual(modules['attn.qkv_proj']['dcu_self_us'], 7)
        self.assertEqual(modules['<root>']['dcu_self_us'], 0)
        self.assertEqual(next(row for row in operators if row['operator_name'] == 'custom::opaque')['dcu_self_us'], 7)

    def test_two_frontend_candidates_remain_ambiguous(self):
        events, devices = fixture()
        second = event('aten::mm', 80, 81, events[0], correlation=4)
        second.thread = 2
        events.append(second)
        records = []
        for thread in (1, 2):
            frontend = raw(0, 8, correlation=4, name='aten::mm')
            frontend.device_type = lambda: 'DeviceType.CPU'
            frontend.start_thread_id = lambda thread=thread: thread
            records.append(frontend)
        _, _, result = build_module_report(events, LABELS, records + [devices[0]])
        self.assertEqual(result['event_counts']['ambiguous_cpu_links'], 1)
        self.assertEqual(result['event_counts'].get('namespace_resolved_device_events', 0), 0)

    def test_runtime_only_candidate_is_not_used_as_frontend(self):
        events, devices = fixture()
        events[3].name = 'hipLaunchKernel'
        runtime = raw(99, 8, correlation=4, name='hipLaunchKernel')
        runtime.device_type = lambda: 'DeviceType.CPU'
        runtime.start_thread_id = lambda: 1
        _, _, result = build_module_report(events, LABELS, [runtime, devices[0]])
        self.assertEqual(result['event_counts']['missing_cpu_links'], 1)
        self.assertEqual(result['event_counts'].get('owned_device_events', 0), 0)


if __name__ == '__main__':
    unittest.main()
