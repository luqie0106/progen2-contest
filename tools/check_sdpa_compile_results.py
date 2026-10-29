#!/usr/bin/env python3
"""Validate and compare saved four-group results; never select an older run."""
import argparse
import json
from pathlib import Path
import statistics

GROUPS = ('baseline', 'sdpa', 'compile', 'combined')


def check(root):
    config = dict(line.split('=', 1) for line in (root / 'configuration.txt').read_text().splitlines())
    commit = (root / 'commit.txt').read_text().strip()
    for round_no in range(1, int(config['rounds']) + 1):
        groups = {}
        for group in GROUPS:
            paths = list((root / 'bench' / f'round{round_no}-{group}').glob('*/result.json'))
            if len(paths) != 1:
                raise ValueError(f'Expected exactly one result for round {round_no} {group}: {paths}')
            data = json.loads(paths[0].read_text())
            assert data['status'] == 'completed', paths[0]
            assert data['git_commit'] == commit, paths[0]
            assert data['warmup_per_load'] == 3 and data['repeat_per_load'] == 5
            meta = data['solution_metadata']
            assert meta['precision'] == 'fp32'
            if group == 'baseline':
                assert Path(data['submission']).name == 'baseline'
                assert meta['team_name'] == 'starter_fp32_baseline'
            else:
                assert Path(data['submission']).name == 'sdpa_compile'
                assert meta['qkv_layout'] == 'native'
                assert meta['attention_backend'] == (config['attention_backend'] if group in ('sdpa', 'combined') else 'original')
                assert meta['compile_settings'] == {'scope': 'compile-mlp' if group in ('compile', 'combined') else 'original', 'mode': 'default', 'dynamic': 'auto'}
                assert len(meta['compiled_targets']) == (27 if group in ('compile', 'combined') else 0)
                assert meta['patched_attention_modules'] == (27 if group in ('sdpa', 'combined') else 0)
            groups[group] = {}
            for load in data['loads']:
                assert len(load['warmups']) == 3 and len(load['runs']) == 5
                for run in load['runs']:
                    assert run['same'] == run['total'] == load['batch_size'] * load['new_tokens'], (group, load['load_id'])
                    assert run['consistency_rate'] == 1.0
                    if group != 'baseline':
                        assert run['compile']['available']
                        assert run['compile']['new_backend_invocations'] == 0, (group, load['load_id'], 'measured compilation')
                groups[group][load['load_id']] = statistics.mean(r['time_s'] for r in load['runs'])
        assert len(groups['baseline']) == 4
        assert all(set(rows) == set(groups['baseline']) for rows in groups.values())
        print(f'Round {round_no}: all four groups consistent; no measured compile callbacks.')
        for load_id, base in groups['baseline'].items():
            times = {group: rows[load_id] for group, rows in groups.items()}
            print(f"{load_id}: " + ', '.join(f'{g}={v:.6f}s ({(v/base-1)*100:+.2f}% vs baseline)' for g, v in times.items()))
            print(f"  compile added to SDPA: {(times['combined']/times['sdpa']-1)*100:+.2f}%; SDPA added to compile: {(times['combined']/times['compile']-1)*100:+.2f}% elapsed")
    print('Saved Benchmark diagnostics only; not an official contest score. Negative elapsed change means faster.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    check(parser.parse_args().run_root)
