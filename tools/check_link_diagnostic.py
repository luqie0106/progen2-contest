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


if __name__ == '__main__':
    unittest.main()
