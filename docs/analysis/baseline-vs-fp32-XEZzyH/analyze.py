"""Validate the explicit ABBA archive and recompute all statistics, without inference."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
REPO = Path(__file__).resolve().parents[3]
SHA = '0aeb59871bf593120dd5ccad3234e27fb1d7e225'
RUNTIME = '48777bcc869c3f3eaa32d29a5b560f40b61069da'
GROUPS = ('A1', 'B1', 'B2', 'A2')
STATUS = '## integration/fp32-optimized...origin/integration/fp32-optimized\n?? checkpoints'
archive_data = args.archive.read_bytes()
manifest = {}
def git_blob(path):
    return subprocess.check_output(['git', '-C', str(REPO), 'show', SHA+':'+path])
CASES = json.loads(git_blob('public_test_data/public_cases.json'))['loads']
assert len(CASES) == 4
assert git_blob('baseline/solution.py') == subprocess.check_output(['git', '-C', str(REPO), 'show', '92dcdaa:baseline/solution.py'])
with tarfile.open(args.archive) as archive:
    members = archive.getmembers()
    assert all(m.isfile() or m.isdir() for m in members)
    assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
    assert {m.name.split('/')[0] for m in members} == {'abba.XEZzyH'}
    file_members = [m for m in members if m.isfile()]
    assert len({m.name for m in file_members}) == len(file_members)
    data = {m.name: archive.extractfile(m).read() for m in file_members}

def read(path):
    content = data['abba.XEZzyH/'+path]
    manifest[path] = dict(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))
    return content.decode()
def load(path):
    return json.loads(read(path))
def stamp(text):
    return datetime.fromisoformat(text.strip().replace('Z', '+00:00'))
assert read('commit.txt').strip() == SHA
assert read('git-status.txt').strip() == STATUS
config = dict(line.split('=', 1) for line in read('configuration.txt').splitlines())
assert config == dict(branch='integration/fp32-optimized', commit=SHA, validated_runtime=RUNTIME,
    A='baseline', B='rope_fp32_fused_mlp', order='A1,B1,B2,A2', device='cuda:0',
    warmup_per_load='3', repeat_per_load='5', workloads='all_four_existing_public_cases',
    candidate_precision='fp32', candidate_attention_backend='sdpa-math', candidate_qkv_layout='native',
    candidate_mlp_variant='custom-gelu', compile_enabled='false', kv_cache_optimization='false', profiler='false')
source_hashes = {}
for line in read('source-sha256.txt').splitlines():
    digest, path = line.split(None, 1)
    assert hashlib.sha256(git_blob(path)).hexdigest() == digest, path
    source_hashes[path] = digest
assert set(source_hashes) == {'baseline/solution.py','rope_fp32_fused_mlp/solution.py','rope_fp32_fused/kernel.py',
    'mlp_fusion/triton_gelu.py','tools/benchmark_inference.py','public_test.py','public_test_data/public_cases.json'}
full_environment_log = read('environment-full-hash.log')
weight_hash = '545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2'
assert 'model SHA256: '+weight_hash.upper() in full_environment_log and 'ENVIRONMENT_CHECK_PASSED' in full_environment_log
records = {}; stage_stats = {}; environments = {}; intervals = {}; snapshots = {}
measured_calls = compared_positions = warmup_calls = 0
for group in GROUPS:
    target = 'baseline' if group.startswith('A') else 'rope_fp32_fused_mlp'
    assert read(group+'/submission.txt').strip() == target
    assert read(group+'/commit.txt').strip() == SHA
    assert read(group+'/git-status.txt').strip() == STATUS
    paths = [p for p in data if p.startswith('abba.XEZzyH/'+group+'/results/') and p.endswith('/result.json')]
    assert len(paths) == 1, (group, paths)
    relative = paths[0].split('/', 1)[1]
    r = load(relative)
    assert r['status'] == 'completed' and r['git_commit'] == SHA and r['git_branch'] == 'integration/fp32-optimized'
    assert r['git_status'] == STATUS and r['purpose'] == 'diagnostic_benchmark_not_contest_record'
    assert Path(r['submission']).name == target
    assert r['warmup_per_load'] == 3 and r['repeat_per_load'] == 5
    environments[group] = load(group+'/environment.json')
    assert environments[group] == environments['A1'], group
    env = environments[group]
    assert (r['device'],r['torch'],r['hip']) == (env['device'],env['torch'],env['hip']) == ('BW','2.4.1','6.1.25065')
    assert env['default_dtype'] == 'torch.float32'
    assert 'ENVIRONMENT_CHECK_PASSED' in read(group+'/environment-check.log')
    info = r['solution_metadata']
    assert info['precision'] == 'fp32'
    if target == 'baseline':
        assert info['team_name'] == 'starter_fp32_baseline'
        assert not any(info.get(k) for k in ('rope_cache','rope_expanded','rope_fp32_fused','mlp_fusion_installed'))
    else:
        assert info['attention_backend'] == 'sdpa-math' and info['qkv_layout'] == 'native'
        assert all(info[k] for k in ('rope_cache','rope_expanded','rope_fp32_fused','mlp_fusion_installed'))
        assert info['patched_attention_modules'] == info['rope_cached_modules'] == info['patched_mlp_modules'] == 27
        assert info['mlp_variant'] == 'custom-gelu' and info['mlp_dtype'] == 'float32'
        assert not info['compile_enabled'] and not info['kv_cache_optimization']
        assert info['rope_fusion_options'] == dict(enable_fp_fusion=False,allow_flush_denorm=False,num_stages=1,num_warps=4,reorder_instr=0)
    calls = r['compile_recording']['calls']
    assert not r['compile_recording']['available'] and len(calls) == 32
    assert all(not c['available'] and c['error'] is None for c in calls)
    log = read(group+'/run.log')
    server_path = read(group+'/result-path.txt').strip()
    assert server_path.endswith('/'+relative)
    # The documented server entry is a symlink; the benchmark resolves output_root.
    assert server_path.startswith('/root/progen2-contest/')
    resolved_server_path = '/public/home/xdzs2026_b0651/progen2-contest/'+server_path.removeprefix('/root/progen2-contest/')
    assert 'Benchmark output: '+str(Path(resolved_server_path).parent) in log
    assert 'PASS: '+group+' '+target in read(group+'/check.log')
    assert len(r['loads']) == 4
    stage_stats[group] = []
    for row, case in zip(r['loads'], CASES):
        key = case['id']; n = case['batch_size'] * case['new_tokens']
        assert row['load_id'] == key
        for field in ('batch_size','prefix_tokens','new_tokens'): assert row[field] == case[field]
        assert len(row['warmups']) == 3 and len(row['runs']) == 5
        assert [x['iteration'] for x in row['warmups']] == [1,2,3]
        assert all(not x['available'] and x['phase']=='warmup' and x['error'] is None and math.isfinite(x['elapsed_s']) and x['elapsed_s']>0 for x in row['warmups'])
        values = []
        for index, sample in enumerate(row['runs'], 1):
            assert sample['iteration'] == index and sample['same'] == sample['total'] == n
            assert sample['exact_match'] is True and sample['consistency_rate'] == 1
            t = sample['time_s']; assert math.isfinite(t) and t > 0
            assert f'[{key}] run {index}: {t:.6f}s, same={n}/{n}, consistency=100.00%' in log
            assert sample['compile']['phase'] == 'measured' and sample['compile']['error'] is None
            values.append(t); measured_calls += 1; compared_positions += n
        warmup_calls += 3
        stage_stats[group].append(dict(load_id=key,times_s=values,mean_s=statistics.mean(values),
            sample_stdev_s=statistics.stdev(values),min_s=min(values),max_s=max(values),sum_s=sum(values),
            warmup_elapsed_s=[x['elapsed_s'] for x in row['warmups']]))
    intervals[group] = dict(shell_start=read(group+'/started-utc.txt').strip(),shell_finish=read(group+'/finished-utc.txt').strip(),
        benchmark_start=r['started_utc'],benchmark_finish=r['finished_utc'])
    assert stamp(intervals[group]['shell_start']) <= stamp(r['started_utc']) < stamp(r['finished_utc'])
    assert stamp(r['finished_utc']) < stamp(intervals[group]['shell_finish']).replace(microsecond=999999)
    snapshots[group] = dict(python_process_visible=any(re.search(r'\bpython(?:[0-9.]*)?\b',line) for line in read(group+'/processes.txt').splitlines()[1:]))
    records[group] = r
assert all(stamp(records[a]['finished_utc']) < stamp(records[b]['started_utc']) for a,b in zip(GROUPS,GROUPS[1:]))
rows = []
for i, case in enumerate(CASES):
    v = {g:stage_stats[g][i]['times_s'] for g in GROUPS}
    a = v['A1']+v['A2']; b = v['B1']+v['B2']
    ma = statistics.mean(a); mb = statistics.mean(b)
    gm = {g:statistics.mean(v[g]) for g in GROUPS}
    rows.append(dict(load_id=case['id'],A_count=10,B_count=10,A_mean_s=ma,B_mean_s=mb,
        A_sample_stdev_s=statistics.stdev(a),B_sample_stdev_s=statistics.stdev(b),
        A_min_s=min(a),A_max_s=max(a),B_min_s=min(b),B_max_s=max(b),
        A_total_s=sum(a),B_total_s=sum(b),time_reduction_pct=100*(1-mb/ma),speedup=ma/mb,
        B1_vs_A1_reduction_pct=100*(1-gm['B1']/gm['A1']),B2_vs_A2_reduction_pct=100*(1-gm['B2']/gm['A2']),
        A2_vs_A1_change_pct=100*(gm['A2']/gm['A1']-1),B2_vs_B1_change_pct=100*(gm['B2']/gm['B1']-1),
        all_B_samples_faster_than_all_A_samples=max(b)<min(a),token_consistency_rate=1))
stage_totals = {g:sum(s['sum_s'] for s in stage_stats[g]) for g in GROUPS}
A_total = stage_totals['A1']+stage_totals['A2']; B_total = stage_totals['B1']+stage_totals['B2']
# Hash every original archive file, including preserved logs not parsed above.
for path in data: read(path.split('/',1)[1])
result = dict(status='validated_existing_DCU_ABBA_records',source_archive=args.archive.name,
    archive_sha256=hashlib.sha256(archive_data).hexdigest(),archive_bytes=len(archive_data),git_commit=SHA,
    validated_runtime=RUNTIME,configuration=config,source_hashes=source_hashes,
    environment=environments['A1'],stage_metadata={g:records[g]['solution_metadata'] for g in GROUPS},
    stage_intervals=intervals,process_snapshots=snapshots,
    measured_calls=measured_calls,warmup_calls=warmup_calls,compared_positions=compared_positions,
    stage_statistics=stage_stats,loads=rows,stage_time_sums_s=stage_totals,
    totals=dict(A_time_s=A_total,B_time_s=B_total,saved_time_s=A_total-B_total,
        time_reduction_pct=100*(1-B_total/A_total),speedup=A_total/B_total,
        first_pair_reduction_pct=100*(1-stage_totals['B1']/stage_totals['A1']),
        second_pair_reduction_pct=100*(1-stage_totals['B2']/stage_totals['A2'])),
    note='Development benchmark, not contest submission record. Pooled sample stdev includes process drift; repeated calls are not independent process samples.',
    original_files=manifest)
args.output.mkdir(parents=True,exist_ok=True)
(args.output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ('status','measured_calls','warmup_calls','compared_positions','loads','stage_time_sums_s','totals')},indent=2))
