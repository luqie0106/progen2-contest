"""Offline review only; never runs the model. Usage: python analyze.py INPUT_DIR."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('input', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = args.input
output = args.output
output.mkdir(parents=True, exist_ok=True)
stages = ('A1', 'B1', 'B2', 'A2')
data = {}
files = {}
for stage in stages:
    matches = list((root/stage).glob('*/result.json'))
    assert len(matches) == 1
    path = matches[0]
    d = json.loads(path.read_text())
    assert d['status'] == 'completed'
    assert d['git_commit'] == '4605031fb1e3511cb8b6e5977fab1aa4fd5ab8fc'
    assert d['git_branch'] == 'codex/attention-rope-layout'
    assert d['warmup_per_load'] == 3 and d['repeat_per_load'] == 5
    assert d['submission'].endswith('/' + ('attention_rope_layout' if stage.startswith('B') else 'rope_fp32_fused_mlp'))
    m = d['solution_metadata']
    assert m['precision'] == 'fp32' and m['attention_backend'] == 'sdpa-math'
    assert m['qkv_layout'] == 'native' and m['mlp_dtype'] == 'float32'
    assert m['rope_expanded'] and m['rope_fp32_fused'] and m['mlp_fusion_installed']
    assert not m['compile_enabled'] and not m['kv_cache_optimization']
    assert bool(m.get('rope_full_head_output')) == stage.startswith('B')
    assert len(d['loads']) == 4
    log = (root/(stage+'.log')).read_text()
    for load in d['loads']:
        assert len(load['runs']) == 5 and len(load['warmups']) == 3
        for r in load['runs']:
            assert r['exact_match'] and r['same'] == r['total'] and r['consistency_rate'] == 1
            assert math.isfinite(r['time_s']) and r['time_s'] > 0
            needle = f"[{load['load_id']}] run {r['iteration']}: {r['time_s']:.6f}s"
            assert needle in log, needle
    data[stage] = d
assert [data[s]['started_utc'] for s in stages] == sorted(data[s]['started_utc'] for s in stages)
rows = []
A = B = tokens = 0
for i, load in enumerate(data['A1']['loads']):
    values = {s: [r['time_s'] for r in data[s]['loads'][i]['runs']] for s in stages}
    assert all(data[s]['loads'][i]['load_id'] == load['load_id'] for s in stages)
    means = {s: statistics.mean(v) for s,v in values.items()}
    medians = {s: statistics.median(v) for s,v in values.items()}
    av = values['A1']+values['A2']; bv = values['B1']+values['B2']
    A += sum(av); B += sum(bv)
    tokens += sum(r['total'] for s in stages for r in data[s]['loads'][i]['runs'])
    rows.append(dict(load_id=load['load_id'], times_s=values, stage_mean_s=means,
        stage_median_s=medians, mean_A_s=statistics.mean(av), mean_B_s=statistics.mean(bv),
        decrease_pct=100*(1-statistics.mean(bv)/statistics.mean(av)),
        paired_decrease_pct=[100*(1-means[b]/means[a]) for a,b in [('A1','B1'),('A2','B2')]],
        paired_median_decrease_pct=[100*(1-medians[b]/medians[a]) for a,b in [('A1','B1'),('A2','B2')]],
        A_drift_pct=100*(means['A2']/means['A1']-1)))
precision = list((root/'precision').glob('*/summary.json'))
assert len(precision) == 1
summary = json.loads(precision[0].read_text())
assert summary['all_exact'] and all(r['same']==r['total']==r['public_reference_same'] for r in summary['loads'])
# Hash every raw file, including PT captures and compiler artifacts.
files = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(root.rglob('*')) if p.is_file()}
result = dict(stages=stages, loads=rows, total_A_s=A,total_B_s=B,
    total_decrease_pct=100*(1-B/A),benchmark_token_positions=tokens,
    precision_token_positions=sum(r['total'] for r in summary['loads']),files_sha256=files)
(output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('files_sha256','loads')},indent=2))
