#!/usr/bin/env python3
"""Offline report tests; fixture timings are not performance measurements."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from summarize_torch_compile import summarize


class SummaryChecks(unittest.TestCase):
    def write_result(self, root, label, submission, time, compile=None, batch=1):
        path = root / 'bench' / label / 'fixture'
        path.mkdir(parents=True)
        row = dict(iteration=1, time_s=time, same=256, total=256)
        if compile is not None:
            row['compile'] = compile
        data = dict(status='completed', git_commit='fixture', submission=submission,
                    loads=[dict(load_id='fixture', batch_size=batch, prefix_tokens=32, new_tokens=256, runs=[row])])
        (path / 'result.json').write_text(json.dumps(data))

    def test_missing_old_records_are_not_zero(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            self.write_result(root, 'baseline', '/baseline', 10)
            self.write_result(root, 'compile-mlp', '/torch_compile', 11)
            report = summarize(root)
            self.assertIsNone(report['benchmarks'][0]['loads'][0]['measured_backend_calls'])
            self.assertAlmostEqual(report['comparisons'][0]['elapsed_change_pct'], 10)

    def test_abba_keeps_all_samples_and_marks_measured_compilation(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            compile = dict(available=True, new_backend_invocations=1, new_graph_breaks=0)
            self.write_result(root, 'baseline-1', '/baseline', 10)
            self.write_result(root, 'compile-mlp-1', '/torch_compile', 11, compile)
            self.write_result(root, 'compile-mlp-2', '/torch_compile', 13, compile)
            self.write_result(root, 'baseline-2', '/baseline', 10)
            report = summarize(root)
            self.assertEqual(report['comparisons'][0]['candidate_mean_s'], 12)
            self.assertEqual(len(report['benchmarks']), 4)
            self.assertEqual(len(report['warnings']), 2)

    def test_different_workloads_are_not_compared(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            self.write_result(root, 'baseline', '/baseline', 10, batch=1)
            self.write_result(root, 'compile-mlp', '/torch_compile', 11, batch=8)
            self.assertEqual(summarize(root)['comparisons'], [])


if __name__ == '__main__':
    unittest.main()
