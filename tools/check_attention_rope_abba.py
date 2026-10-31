#!/usr/bin/env python3
"""Recompute one saved full-load Attention RoPE ABBA run without Torch."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics


def review(root):
    stages = ('A1', 'B1', 'B2', 'A2')
    records = {}
    expected_loads = {
        'load1_b1_l32_g256': 256, 'load2_b8_l32_g256': 2048,
        'load3_b4_l32_g512': 2048, 'load4_b4_l512_g64': 256,
    }
    for stage in stages:
        files = list((root / stage).glob('*/result.json'))
        assert len(files) == 1, (stage, 'expected exactly one result.json')
        data = json.loads(files[0].read_text())
        assert data['status'] == 'completed', stage
        assert data['warmup_per_load'] == 3 and data['repeat_per_load'] == 5, stage
        entry = 'attention_rope_layout' if stage.startswith('B') else 'rope_fp32_fused_mlp'
        assert Path(data['submission']).name == entry, stage
        m = data['solution_metadata']
        assert m['precision'] == 'fp32' and m['attention_backend'] == 'sdpa-math', stage
        assert m['qkv_layout'] == 'native' and m['mlp_dtype'] == 'float32', stage
        assert m['rope_expanded'] and m['rope_fp32_fused'] and m['mlp_fusion_installed'], stage
        assert not m['compile_enabled'] and not m['kv_cache_optimization'], stage
        assert bool(m.get('rope_full_head_output')) == stage.startswith('B'), stage
        assert len(data['loads']) == 4, stage
        assert {load['load_id'] for load in data['loads']} == set(expected_loads), stage
        previous = datetime.fromisoformat(data['started_utc'])
        for load in data['loads']:
            assert len(load['warmups']) == 3 and len(load['runs']) == 5, stage
            for run in load['runs']:
                assert run['exact_match'] and run['consistency_rate'] == 1, stage
                assert run['same'] == run['total'] == expected_loads[load['load_id']], stage
                assert 0 < run['time_s'] < float('inf'), stage
                start = datetime.fromisoformat(run['started_utc'])
                end = datetime.fromisoformat(run['finished_utc'])
                assert run['pid'] > 0 and previous <= start <= end, stage
                assert abs((end - start).total_seconds() - run['time_s']) < 0.01, stage
                assert end <= datetime.fromisoformat(data['finished_utc']), stage
                previous = end
        records[stage] = data
    assert len({d['git_commit'] for d in records.values()}) == 1, 'mixed commits'
    assert len({d['git_branch'] for d in records.values()}) == 1, 'mixed branches'
    assert (root / 'commit.txt').read_text().strip() == records['A1']['git_commit']
    for before, after in zip(stages, stages[1:]):
        assert datetime.fromisoformat(records[before]['finished_utc']) < datetime.fromisoformat(records[after]['started_utc']), 'overlapping stages'
    if (root / 'exit-code.txt').exists():
        assert (root / 'exit-code.txt').read_text().strip() == '0', 'runner failed'

    rows = []
    total_a = total_b = 0
    for load_id in expected_loads:
        values = {stage: next(load['runs'] for load in data['loads']
                              if load['load_id'] == load_id)
                  for stage, data in records.items()}
        times = {s: [r['time_s'] for r in runs] for s, runs in values.items()}
        means = {s: statistics.mean(v) for s, v in times.items()}
        a = times['A1'] + times['A2']; b = times['B1'] + times['B2']
        total_a += sum(a); total_b += sum(b)
        row = dict(load_id=load_id, times_s=times, mean_A_s=statistics.mean(a),
                   mean_B_s=statistics.mean(b), decrease_pct=100 * (1-sum(b)/sum(a)),
                   paired_decrease_pct=[100 * (1-means[b]/means[a])
                                        for a, b in [('A1', 'B1'), ('A2', 'B2')]],
                   A_drift_pct=100 * (means['A2']/means['A1']-1),
                   B_drift_pct=100 * (means['B2']/means['B1']-1),
                   max_B_lt_min_A=max(b) < min(a))
        rows.append(row)
    return dict(git_commit=records['A1']['git_commit'], loads=rows,
                measurements=80, matching_token_positions=92160,
                total_A_s=total_a, total_B_s=total_b,
                total_decrease_pct=100 * (1-total_b/total_a),
                positive_in_all_pairs=all(min(r['paired_decrease_pct']) > 0 for r in rows),
                note='Development Benchmark only. All samples retained. Review logs, process snapshots and drift before acceptance; this check does not prove absence of contention.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Exact repeat.XXXXXX directory from this invocation')
    args = parser.parse_args()
    result = review(args.run)
    for row in result['loads']:
        print(f"{row['load_id']}: A={row['mean_A_s']:.6f}s B={row['mean_B_s']:.6f}s decrease={row['decrease_pct']:.2f}% pairs={row['paired_decrease_pct']} A/B drift={row['A_drift_pct']:.2f}%/{row['B_drift_pct']:.2f}%")
    print(f"PASS: 80 full-generation measurements, 92160/92160 matching positions; total decrease={result['total_decrease_pct']:.4f}%; all pairs positive={result['positive_in_all_pairs']}")
    (args.run / 'abba-review.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
