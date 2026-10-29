#!/usr/bin/env python3
"""Offline fixture tests for four-group validation; no inference or DCU claims."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import run_rope_sdpa as subject


class RunChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'commit.txt').write_text('fixture\n')
        self.config = dict(backend='sdpa-auto', rounds=2, phase='all')

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def combined_log(self, label):
        meta = dict(precision='fp32', qkv_layout='native', attention_backend='sdpa-auto',
                    rope_cached_modules=27, patched_attention_modules=27, rope_cache=True,
                    rope_prepared_in_init=True, rope_max_positions=1024,
                    rope_table_count=1, rope_table_bytes=196608)
        (self.root / (label + '.log')).write_text('ROPE_SDPA_METADATA=' + json.dumps(meta) + '\n')

    def profile(self, group):
        folder = self.root / ('short-' + group) / 'fixture'
        result = dict(same=64, total=64, consistency_rate=1.)
        row = dict(result, id=subject.SHORT_LOAD, unprofiled_consistency=result,
                   kernel_launch_api_count=3, unprofiled_wall_time_s=.1, profiled_wall_time_s=.2)
        meta = dict(status='completed', git_commit='fixture', submission=subject.GROUPS[group],
                    options=dict(activities='cpu+cuda', module_scopes=False, trace=True,
                                 measure_unprofiled=True, profile_tokens=8), loads=[row])
        self.write(folder / 'metadata.json', meta)
        trace = [dict(cat='kernel') for _ in range(3)] + [
            dict(cat='cuda_runtime', ph='X', name='hipLaunchKernel') for _ in range(3)]
        trace.append(dict(cat='gpu_memcpy', name='Memcpy HtoD (Host -> Device)'))
        self.write(folder / (subject.SHORT_LOAD + '.trace.json'), dict(traceEvents=trace))
        if group == 'combined':
            self.combined_log('short-combined')
        return folder, meta

    def benchmark(self, label, group):
        cases = json.loads((subject.ROOT / 'public_test_data/public_cases.json').read_text())['loads']
        loads = []
        for case in cases:
            total = case['batch_size'] * case['new_tokens']
            loads.append(dict(load_id=case['id'], runs=[dict(iteration=i, same=total, total=total,
                         consistency_rate=1., exact_match=True, time_s=1.) for i in range(1, 6)]))
        data = dict(status='completed', git_commit='fixture', submission=subject.GROUPS[group],
                    warmup_per_load=3, repeat_per_load=5, loads=loads)
        path = self.root / label / 'fixture/result.json'
        self.write(path, data)
        if group == 'combined':
            self.combined_log(label)
        return path, data

    def test_short_rejects_mismatch_wrong_group_and_inconsistent_launches(self):
        folder, data = self.profile('baseline')
        self.assertEqual(subject.validate_profile(self.root, 'baseline', self.config)['kernel_activities'], 3)
        for field, value in [('same', 63), ('kernel_launch_api_count', 4)]:
            original = data['loads'][0][field]
            data['loads'][0][field] = value
            self.write(folder / 'metadata.json', data)
            with self.assertRaises(ValueError):
                subject.validate_profile(self.root, 'baseline', self.config)
            data['loads'][0][field] = original
        data['submission'] = 'rope_sdpa'
        self.write(folder / 'metadata.json', data)
        with self.assertRaisesRegex(ValueError, 'Wrong submission'):
            subject.validate_profile(self.root, 'baseline', self.config)

    def test_full_benchmark_rejects_missing_load_and_character_mismatch(self):
        path, data = self.benchmark('round1-rope', 'rope')
        self.assertEqual(len(subject.validate_benchmark(self.root, 'round1-rope', 'rope', self.config)), 4)
        data['loads'][0]['runs'][0]['same'] -= 1
        self.write(path, data)
        with self.assertRaisesRegex(ValueError, 'Full-generation mismatch'):
            subject.validate_benchmark(self.root, 'round1-rope', 'rope', self.config)
        data['loads'].pop()
        self.write(path, data)
        with self.assertRaisesRegex(ValueError, 'Missing/duplicate'):
            subject.validate_benchmark(self.root, 'round1-rope', 'rope', self.config)

    def test_all_expected_groups_and_combined_metadata_are_required(self):
        self.write(self.root / 'configuration.json', self.config)
        for group in subject.GROUPS:
            self.profile(group)
            for round in (1, 2):
                self.benchmark(f'round{round}-{group}', group)
        with redirect_stdout(io.StringIO()):
            result = subject.summarize(self.root)
        self.assertEqual(len(result['short']), 4)
        self.assertEqual(len(result['benchmarks']), 8)
        (self.root / 'round2-combined.log').write_text('')
        with self.assertRaisesRegex(ValueError, 'Missing/duplicate combined metadata'):
            subject.validate_benchmark(self.root, 'round2-combined', 'combined', self.config)

    def test_failed_command_preserves_log_and_raises(self):
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'failed'):
            subject.run(self.root, 'failed', [sys.executable, '-c', "raise RuntimeError('fixture failure')"], dict(os.environ))
        self.assertIn('fixture failure', (self.root / 'failed.log').read_text())


if __name__ == '__main__':
    unittest.main()
