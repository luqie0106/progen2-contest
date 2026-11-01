"""Offline audit of committed evidence; no torch import or device access."""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import statistics
import tarfile

BASE = '8a0d526b5f7ce49a30736d05c841aee093e30c01'
ROOT = Path(__file__).resolve().parent
def blob(path):
    return subprocess.check_output(['git', 'show', BASE + ':' + path])

summary = json.loads(blob('reports/fp32-current-evidence/summary.json'))
raw = blob('reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz')
out = {'baseline': BASE, 'run_commit': summary['identity']['git_commit'],
       'environment': summary['environment'], 'archive_sha256': hashlib.sha256(raw).hexdigest(), 'profiles': {}}
archive = tarfile.open(fileobj=io.BytesIO(raw))
boundary_rows = []

def describe(values):
    return {'count': len(values), 'sum_us': sum(values),
            'median_us': statistics.median(values), 'min_us': min(values),
            'max_us': max(values)}

def interval_busy(events, start, end):
    intervals = sorted((max(start, e['ts']), min(end, e['ts'] + e['dur']))
                       for e in events if e['ts'] < end and e['ts'] + e['dur'] > start)
    total, cursor = 0, start
    for left, right in intervals:
        total += max(0, right - max(left, cursor))
        cursor = max(cursor, right)
    return total

for batch in (1, 8):
    launches = json.loads(blob(f'reports/fp32-current-evidence/profile-B{batch}-launches.json'))
    member = next(m for m in archive.getmembers() if f'/profile-B{batch}/' in m.name and m.name.endswith('.trace.json'))
    events = json.load(archive.extractfile(member))['traceEvents']
    kernels = collections.defaultdict(list)
    for e in events:
        if e.get('cat') == 'kernel':
            kernels[e.get('args', {}).get('correlation')].append(e)
    stats = {}
    for op in ('aten::native_layer_norm', 'aten::add'):
        rows = [x for x in launches if x['operator'] == op]
        ks = [e for row in rows for e in kernels[row['correlation']]]
        assert len(ks) == sum(x['linked_kernels'] for x in rows)
        stats[op] = {'launches': len(rows), 'kernels': len(ks),
                     'api_wall_us': sum(x['api_wall_us'] for x in rows),
                     'gpu_us': sum(e['dur'] for e in ks),
                     'kernel_names': dict(collections.Counter(e['name'] for e in ks))}
    p = summary['profiles'][f'profile-B{batch}']
    runtime = collections.defaultdict(list)
    for e in events:
        if e.get('cat') == 'cuda_runtime':
            runtime[e.get('args', {}).get('correlation')].append(e)
    selected = []
    for launch in launches:
        if launch['operator'] not in ('aten::add', 'aten::native_layer_norm'):
            continue
        assert len(runtime[launch['correlation']]) == len(kernels[launch['correlation']]) == 1
        rt = runtime[launch['correlation']][0]
        selected.append((launch, rt, kernels[launch['correlation']][0]))
    blocks = sorted((e for e in events if e.get('cat') == 'user_annotation'
                     and e['name'].endswith(' [ProGenBlock]')), key=lambda e: e['ts'])
    ln = sorted((x for x in selected if x[0]['operator'] == 'aten::native_layer_norm'),
                key=lambda x: x[1]['ts'])
    activities = [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    assert len(blocks) == 216
    samples = []
    for block in blocks:
        # Synchronous CPU scope identifies the Block; GPU ownership uses correlation only.
        adds = sorted((x for x in selected if x[0]['operator'] == 'aten::add'
                       and x[1]['pid'] == block['pid'] and x[1]['tid'] == block['tid']
                       and block['ts'] <= x[1]['ts']
                       and x[1]['ts'] + x[1]['dur'] <= block['ts'] + block['dur']),
                      key=lambda x: x[1]['ts'])
        assert len(adds) == 2, (block['name'], len(adds))
        first, second = adds
        following = next(x for x in ln if x[1]['ts'] > second[1]['ts'])
        layer = int(block['name'].split('transformer.h.')[1].split(' ')[0])
        expected_ln = (f'module::transformer.h.{layer + 1}.ln_1 [LayerNorm]' if layer < 26
                       else 'module::transformer.ln_f [LayerNorm]')
        owners = [e for e in events if e.get('cat') == 'user_annotation'
                  and e['name'].endswith(' [LayerNorm]')
                  and e['pid'] == following[1]['pid'] and e['tid'] == following[1]['tid']
                  and e['ts'] <= following[1]['ts']
                  and following[1]['ts'] + following[1]['dur'] <= e['ts'] + e['dur']]
        assert len(owners) == 1 and owners[0]['name'] == expected_ln
        assert first[2]['args']['stream'] == second[2]['args']['stream'] == following[2]['args']['stream']
        row = {'batch': batch, 'block_scope': block['name'], 'block_cpu_start_us': block['ts'],
               'first_add_correlation': first[0]['correlation'],
               'second_add_correlation': second[0]['correlation'],
               'following_ln_correlation': following[0]['correlation'], 'following_ln_scope': expected_ln,
               'first_add_gpu_us': first[2]['dur'], 'second_add_gpu_us': second[2]['dur'],
               'first_add_api_us': first[1]['dur'], 'second_add_api_us': second[1]['dur']}
        for label, left, right in [('add_to_add', first[2], second[2]),
                                   ('add_to_ln', second[2], following[2])]:
            start, end = left['ts'] + left['dur'], right['ts']
            row[label + '_gap_us'] = end - start
            # Preserve timestamp overlap as evidence; do not interpret it as negative idle.
            row[label + '_timestamp_overlap_us'] = max(0, start - end)
            row[label + '_other_device_busy_us'] = interval_busy(activities, start, end) if end >= start else 0
            row[label + '_captured_idle_us'] = max(0, end - start) - row[label + '_other_device_busy_us']
        samples.append(row)
    boundary_rows.extend(samples)
    out['profiles'][str(batch)] = {'trace': member.name, 'trace_sha256': hashlib.sha256(archive.extractfile(member).read()).hexdigest(),
                                 'operators': stats, 'timeline': p['timeline'],
                                 'module_rows': [x for x in p['category_self'] if x['group'] in ('LayerNorm', 'ProGenBlock')],
                                 'normalization': p['normalization'],
                                 'boundary_summary': {key: describe([r[key] for r in samples]) for key in samples[0]
                                                      if key.endswith(('_gpu_us', '_api_us', '_gap_us', '_busy_us', '_idle_us', '_overlap_us'))}}
with ROOT.joinpath('boundary_samples.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(boundary_rows[0]))
    writer.writeheader()
    writer.writerows(boundary_rows)
ROOT.joinpath('evidence_analysis.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({b: p['operators'] for b, p in out['profiles'].items()}, indent=2))
