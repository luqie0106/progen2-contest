#!/usr/bin/env python3
"""Exercise acceptance gates with saved-artifact fixtures, no DCU required."""
import json
from pathlib import Path
import tempfile
import unittest

from summarize_mlp_fp32 import summarize


class Checks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cases = {'x': dict(batch_size=1, prefix_tokens=32, new_tokens=256)}
        self.put('configuration.json', dict(variant='compile-mlp', dtype='float32'))
        self.put('precision/run/metadata.json', dict(status='completed', full_workloads=True, git_commit='abc'))
        self.put('precision/run/summary.json', dict(all_exact=True, loads=[dict(load_id='x', same=256, total=256,
                 public_reference_same=256, public_reference_total=256)]))
        for role in ('reference', 'candidate'):
            self.put(f'precision/run/{role}_metadata.json', dict(parameter_dtypes=['torch.float32']))
        for group in ('A1', 'B1', 'B2', 'A2'):
            info = dict(precision='fp32', mlp_variant='compile-mlp', mlp_dtype='float32')
            run = dict(time_s=1.0, same=256, total=256, compile=dict(available=True,
                       new_backend_invocations=0, new_recompilation_events=0, new_graph_breaks=0))
            self.put(f'{group}/results/run/result.json', dict(status='completed', git_commit='abc',
                     submission='baseline' if group.startswith('A') else 'mlp_fusion',
                     warmup_per_load=3, repeat_per_load=5, solution_metadata=info,
                     loads=[dict(load_id='x', **self.cases['x'], warmups=[{}]*3, runs=[run]*5)]))

    def put(self, name, value):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value), encoding='utf-8')

    def change(self, name, edit):
        value = json.loads((self.root / name).read_text())
        edit(value)
        self.put(name, value)

    def test_accept(self):
        self.assertEqual(summarize(self.root, self.cases)['status'], 'accepted_artifacts')

    def test_precision_failures(self):
        self.change('precision/run/summary.json', lambda x: x['loads'][0].update(same=255))
        with self.assertRaisesRegex(ValueError, 'Token acceptance'):
            summarize(self.root, self.cases)

    def test_short_diagnostic(self):
        self.change('precision/run/metadata.json', lambda x: x.update(full_workloads=False))
        with self.assertRaisesRegex(ValueError, 'Full precision'):
            summarize(self.root, self.cases)

    def test_measured_compilation(self):
        self.change('B1/results/run/result.json', lambda x: x['loads'][0]['runs'][0]['compile'].update(new_backend_invocations=1))
        with self.assertRaisesRegex(ValueError, 'during measurement'):
            summarize(self.root, self.cases)

    def test_wrong_commit(self):
        self.change('B2/results/run/result.json', lambda x: x.update(git_commit='other'))
        with self.assertRaisesRegex(ValueError, 'commit mismatch'):
            summarize(self.root, self.cases)

    def test_benchmark_mismatch(self):
        self.change('B2/results/run/result.json', lambda x: x['loads'][0]['runs'][0].update(same=255))
        with self.assertRaisesRegex(ValueError, 'generation mismatch'):
            summarize(self.root, self.cases)


if __name__ == '__main__':
    unittest.main()
