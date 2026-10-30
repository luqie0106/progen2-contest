"""Offline analysis only: read archived traces; write derived artifacts here."""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
SOURCE = args.archive.expanduser().resolve()
OUT = args.output.expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)


def quantile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q
    i = int(x)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (x - i)


def split_gap(start, end, first_entry, first_return):
    """Partition captured-work evidence; API return is not a hardware queue timestamp."""
    entry = min(end, max(start, first_entry))
    returned = min(end, max(start, first_return))
    assert start <= entry <= returned <= end
    return entry-start, returned-entry, end-returned


assert split_gap(0, 10, 3, 5) == (3, 2, 5)
assert split_gap(0, 10, -3, -1) == (0, 0, 10)
assert split_gap(0, 10, -3, 12) == (0, 10, 0)
assert split_gap(0, 10, 12, 15) == (10, 0, 0)


results = []
with tarfile.open(SOURCE) as archive:
    members = archive.getmembers()
    for group in ('eager', 'custom-gelu'):
        meta = json.load(archive.extractfile(next(m for m in members if '/' + group + '/' in m.name and m.name.endswith('metadata.json'))))
        assert meta['status'] == 'completed'
        assert meta['git_commit'] == '3559e68f182baf3411c1e1156958588deabb7658'
        assert meta['solution_metadata']['mlp_variant'] == group
        assert meta['solution_metadata']['mlp_dtype'] == 'float32'
        assert meta['options']['module_scopes'] is False
        assert meta['options']['load'] == ['load1_b1_l32_g256', 'load2_b8_l32_g256']
        for load in meta['loads']:
            assert load['same'] == load['total'] and load['status'] == 'completed'
            member = next(m for m in members if '/' + group + '/' in m.name and m.name.endswith(load['id'] + '.trace.json'))
            raw = archive.extractfile(member).read()
            events = json.loads(raw)['traceEvents']
            devices = sorted((e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset') and e.get('ph') == 'X'), key=lambda e: e['ts'])
            runtime = collections.defaultdict(list)
            cpu = collections.defaultdict(list)
            for e in events:
                if e.get('cat') == 'cuda_runtime':
                    runtime[e['args']['correlation']].append(e)
                elif e.get('cat') == 'cpu_op':
                    cpu[e.get('args', {}).get('External id')].append(e)
            assert len({(e['args'].get('device'), e['args'].get('stream')) for e in devices}) == 1
            links = [runtime[e['args']['correlation']] for e in devices]
            assert all(len(r) == 1 for r in links)
            # Suffix minima cover ALL future captured device work, not just next work.
            suffix = [float('inf')] * (len(devices) + 1)
            suffix_return = [float('inf')] * (len(devices) + 1)
            for i in range(len(devices) - 1, -1, -1):
                suffix[i] = min(suffix[i + 1], links[i][0]['ts'])
                suffix_return[i] = min(suffix_return[i + 1], links[i][0]['ts'] + links[i][0]['dur'])
            merged = []
            gaps = []
            for i, e in enumerate(devices):
                a, b = e['ts'], e['ts'] + e['dur']
                if merged and a > merged[-1][1]:
                    start = merged[-1][1]
                    rt = links[i][0]
                    ops = cpu[rt['args'].get('External id')]
                    ops = [o for o in ops if o['pid'] == rt['pid'] and o['tid'] == rt['tid'] and o['ts'] <= rt['ts'] and o['ts'] + o['dur'] >= rt['ts'] + rt['dur']]
                    gaps.append(dict(start_us=start, duration_us=a-start, next_runtime=rt['name'], correlation=e['args']['correlation'], next_op=ops[0]['name'] if len(ops)==1 else 'unavailable', runtime_entry_after_gap_us=rt['ts']-start, no_future_captured_work_entered_runtime=suffix[i] > start))
                    host, inflight, returned = split_gap(start, a, suffix[i], suffix_return[i])
                    gaps[-1].update(host_before_any_future_api_us=host, after_entry_before_any_return_us=inflight,
                                    after_any_future_api_return_us=returned,
                                    earliest_future_api_entry_relative_us=suffix[i]-start,
                                    earliest_future_api_return_relative_us=suffix_return[i]-start)
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a,b])
            busy = sum(b-a for a,b in merged)
            span = merged[-1][1] - merged[0][0]
            kernels = [e for e in devices if e['cat'] == 'kernel']
            launches = sorted(links[i][0]['ts'] for i,e in enumerate(devices) if e['cat']=='kernel')
            launch_intervals = [b-a for a,b in zip(launches, launches[1:])]
            custom = [e for e in kernels if e['name']=='_gelu']
            # ATen operations remain operators, not claimed native module attribution.
            aten_devices = collections.defaultdict(lambda: dict(count=0, duration_us=0.0))
            linked_names = []
            missing = 0
            for e, rs in zip(devices,links):
                r=rs[0]
                ops=cpu[r['args'].get('External id')]
                ops=[o for o in ops if o['pid']==r['pid'] and o['tid']==r['tid'] and o['ts']<=r['ts'] and o['ts']+o['dur']>=r['ts']+r['dur']]
                if len(ops)==1:
                    linked_names.append(ops[0]['name'])
                    entry=aten_devices[ops[0]['name']];entry['count']+=1;entry['duration_us']+=e['dur']
                else:
                    linked_names.append(None)
                    missing+=1
            pattern = ['aten::mul', 'aten::pow', 'aten::mul', 'aten::add', 'aten::mul', 'aten::tanh', 'aten::add', 'aten::mul']
            chains = []
            for i in range(len(devices)-7):
                if linked_names[i:i+8] == pattern and all(e['cat']=='kernel' for e in devices[i:i+8]):
                    chain = devices[i:i+8]
                    chains.append(dict(kernel_sum_us=sum(e['dur'] for e in chain),
                        internal_idle_us=sum(max(0,b['ts']-a['ts']-a['dur']) for a,b in zip(chain,chain[1:])),
                        launch_intervals_us=[links[j+1][0]['ts']-links[j][0]['ts'] for j in range(i,i+7)]))
            assert len(chains) == (216 if group=='eager' else 0)
            row=dict(group=group, load=load['id'], trace_sha256=hashlib.sha256(raw).hexdigest(), wall_ms=load['profiled_wall_time_s']*1000, kernels=len(kernels), copies=sum(e['cat']=='gpu_memcpy' for e in devices), envelope_ms=span/1000, busy_ms=busy/1000, idle_ms=(span-busy)/1000, gap_count=len(gaps), gap_median_us=quantile([g['duration_us'] for g in gaps],.5), gap_p90_us=quantile([g['duration_us'] for g in gaps],.9), gap_p99_us=quantile([g['duration_us'] for g in gaps],.99), no_future_submitted_gap_ms=sum(g['duration_us'] for g in gaps if g['no_future_captured_work_entered_runtime'])/1000, launch_interval_median_us=quantile(launch_intervals,.5), custom_gelu_count=len(custom), custom_gelu_duration_ms=sum(e['dur'] for e in custom)/1000, unique_runtime_links=len(devices), unavailable_aten_links=missing, linked_aten_device_activities=dict(aten_devices), largest_gaps=sorted(gaps,key=lambda g:g['duration_us'],reverse=True)[:10])
            results.append(row)
            row['gap_partition_ms'] = {key: sum(g[key] for g in gaps)/1000 for key in (
                'host_before_any_future_api_us', 'after_entry_before_any_return_us', 'after_any_future_api_return_us')}
            assert abs(sum(row['gap_partition_ms'].values())-row['idle_ms']) < 1e-6
            row['positive_next_runtime_entry_delay_median_us'] = quantile([g['runtime_entry_after_gap_us'] for g in gaps if g['runtime_entry_after_gap_us']>0], .5)
            row['source_assisted_gelu_chains'] = dict(count=len(chains),
                kernel_sum_ms=sum(c['kernel_sum_us'] for c in chains)/1000,
                internal_idle_ms=sum(c['internal_idle_us'] for c in chains)/1000,
                launch_interval_median_us=statistics.median([x for c in chains for x in c['launch_intervals_us']]) if chains else None)
            name=f"{group}-{'b1' if 'b1_' in load['id'] else 'b8'}"
            with (OUT / (name+'-gaps.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(gaps[0]));writer.writeheader();writer.writerows(gaps)
            print(name, json.dumps({k:v for k,v in row.items() if k not in ('largest_gaps','linked_aten_device_activities','trace_sha256')},ensure_ascii=False))
            print('aten', {k:v for k,v in aten_devices.items() if k in ('aten::tanh','aten::pow','aten::addmm')})

(OUT/'analysis.json').write_text(json.dumps(dict(archive_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),results=results),ensure_ascii=False,indent=2),encoding='utf-8')
