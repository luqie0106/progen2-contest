"""Offline m7yCB2 audit. No inference, code changes, or server access."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
rows = []


def percentile(xs, q):
    xs = sorted(xs)
    pos = (len(xs)-1)*q
    i = int(pos)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(pos-i)


with tarfile.open(args.archive) as archive:
    members = archive.getmembers()
    metas = [m for m in members if m.name.endswith('metadata.json')]
    assert len(metas) == 8
    seen = set()
    for member in metas:
        metadata = json.load(archive.extractfile(member))
        parts = member.name.split('/')
        direction, activity, variant = parts[1:4]
        seen.add((direction, activity, variant))
        assert metadata['status'] == 'completed'
        assert metadata['git_commit'] == '81ae2a6ca7d7a33ed1cdc72377623ec8f12fac6a'
        assert metadata['torch'] == '2.4.1' and metadata['hip'] == '6.1.25065'
        assert metadata['options']['activities'] == activity
        assert metadata['options']['measure_unprofiled'] is True
        assert metadata['options']['module_scopes'] is False
        assert metadata['solution_metadata']['mlp_variant'] == variant
        assert metadata['solution_metadata']['mlp_dtype'] == 'float32'
        assert metadata['options']['load'] == ['load1_b1_l32_g256', 'load2_b8_l32_g256']
        for load in metadata['loads']:
            assert load['status']=='completed' and load['same']==load['total']
            assert load['unprofiled_consistency']['same']==load['unprofiled_consistency']['total']
            r = dict(direction=direction, activity=activity, variant=variant, load=load['id'],
                metadata_path=member.name, started_utc=metadata['started_utc'],
                unprofiled_ms=load['unprofiled_wall_time_s']*1000,
                profiled_ms=load['profiled_wall_time_s']*1000,
                profiled_minus_unprofiled_ms=(load['profiled_wall_time_s']-load['unprofiled_wall_time_s'])*1000,
                profiled_over_unprofiled_pct=100*(load['profiled_wall_time_s']/load['unprofiled_wall_time_s']-1),
                postprocessing_s={k:v for k,v in load['phase_times_s'].items() if k in ('profiler_stop_and_collect','key_averages','chrome_trace_export')})
            if activity == 'cpu+cuda':
                trace_name = member.name.rsplit('/',1)[0]+'/'+load['id']+'.trace.json'
                raw = archive.extractfile(trace_name).read()
                events = json.loads(raw)['traceEvents']
                devices = sorted([e for e in events if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')], key=lambda e:e['ts'])
                runtime = collections.defaultdict(list)
                for e in events:
                    if e.get('cat')=='cuda_runtime':runtime[e['args']['correlation']].append(e)
                links = [runtime[e['args']['correlation']] for e in devices]
                assert all(len(x)==1 for x in links)
                assert len({(e['args'].get('device'),e['args'].get('stream')) for e in devices})==1
                entries=[float('inf')]*(len(devices)+1)
                returns=[float('inf')]*(len(devices)+1)
                for i in range(len(devices)-1,-1,-1):
                    rt=links[i][0]
                    entries[i]=min(entries[i+1],rt['ts'])
                    returns[i]=min(returns[i+1],rt['ts']+rt['dur'])
                merged=[];gaps=[]
                for i,e in enumerate(devices):
                    start,end=e['ts'],e['ts']+e['dur']
                    if merged and start>merged[-1][1]:
                        a=merged[-1][1];b=start
                        first_entry=min(b,max(a,entries[i]));first_return=min(b,max(a,returns[i]))
                        assert a<=first_entry<=first_return<=b
                        gaps.append(dict(start_us=a,duration_us=b-a,host_us=first_entry-a,inflight_us=first_return-first_entry,returned_wait_proxy_us=b-first_return,next_runtime_entry_delay_us=links[i][0]['ts']-a,correlation=e['args']['correlation']))
                    if merged and start<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],end)
                    else:merged.append([start,end])
                busy=sum(b-a for a,b in merged);envelope=merged[-1][1]-merged[0][0]
                r.update(kernels=sum(e['cat']=='kernel' for e in devices),copies=sum(e['cat']=='gpu_memcpy' for e in devices),busy_ms=busy/1000,idle_ms=(envelope-busy)/1000,
                    host_ms=sum(g['host_us'] for g in gaps)/1000,inflight_ms=sum(g['inflight_us'] for g in gaps)/1000,
                    returned_wait_proxy_ms=sum(g['returned_wait_proxy_us'] for g in gaps)/1000,
                    next_entry_signed_median_us=percentile([g['next_runtime_entry_delay_us'] for g in gaps],.5),
                    next_entry_signed_p90_us=percentile([g['next_runtime_entry_delay_us'] for g in gaps],.9),
                    trace_sha256=hashlib.sha256(raw).hexdigest())
                assert abs(r['host_ms']+r['inflight_ms']+r['returned_wait_proxy_ms']-r['idle_ms'])<1e-6
                with (args.output/f'{direction}-{variant}-{load["id"]}-gaps.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(gaps[0]));w.writeheader();w.writerows(gaps)
            rows.append(r)
    assert seen == {(d,a,v) for d in ('forward','reverse') for a in ('cpu','cpu+cuda') for v in ('eager','custom-gelu')}

result=dict(archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),rows=rows)
(args.output/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
for r in rows:
    if 'b8_' in r['load']:print({k:v for k,v in r.items() if k not in ('metadata_path','trace_sha256','postprocessing_s')})
