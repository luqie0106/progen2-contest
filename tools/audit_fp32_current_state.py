#!/usr/bin/env python3
"""Offline provenance, output/log checks and host/device evidence for explicit inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from analyze_launch_overhead import analyze
from check_profile_accounting import check_run
from summarize_fp32_current_state import LOADS, PIN

ROOT=Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run=args.session.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    # Verify and restore exact omitted archive files only; never overwrite original bytes.
    files={}
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            path=(ROOT/member.name).resolve()
            if not path.is_relative_to(run.parent):
                raise ValueError('Unexpected archive path: '+member.name)
            data=archive.extractfile(member).read()
            if path.exists():
                assert path.read_bytes()==data, str(path)
            else:
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            files[member.name]=sha(data)
    m=json.loads((run/'manifest.json').read_text())
    assert m['git_commit']==m['git_commit_after']==PIN
    assert m['git_status_short']==m['git_status_after']
    tracked=subprocess.check_output(['git','ls-tree','-rz','--name-only',PIN]).decode().split('\0')
    source_matches=[]
    for name in tracked:
        if not name:
            continue
        actual=sha(subprocess.check_output(['git','show',PIN+':'+name]))
        assert m['source_sha256'].get(name)==actual, name
        source_matches.append(name)
    cases={x['id']:x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']}
    measurements=[]
    for stage in ('A1','B1','B2','A2'):
        d=json.loads(next((run/stage/'raw').glob('*/result.json')).read_text())
        captures=json.loads((run/stage/'outputs.json').read_text())
        log=(run/(stage+'.log')).read_text()
        ends=re.findall(r'MEASURE_END pid=(\d+) load=(\S+) iteration=(\d+) utc=(\S+) time_s=([\d.]+)',log)
        assert len(ends)==20
        for load in d['loads']:
            for row in load['runs']:
                capture=next(c for c in captures if c['load']==load['load_id'] and c['run']==row['iteration'])
                ref=cases[load['load_id']]['reference_outputs']
                assert capture['outputs']==ref
                same=sum(a==b for x,y in zip(capture['outputs'],ref) for a,b in zip(x,y))
                total=int(load['batch_size'])*int(load['new_tokens'])
                assert same==total==row['same']==row['total']
                end=next(e for e in ends if e[1]==load['load_id'] and int(e[2])==row['iteration'])
                assert int(end[0])==row['pid'] and abs(float(end[4])-row['time_s'])<5.1e-10
                measurements.append(dict(stage=stage,load=load['load_id'],iteration=row['iteration'],same=same,total=total))
    results={}
    for label in ('profile-B1','profile-B8'):
        raw=next((run/label/'raw').glob('*/metadata.json')).parent
        accounting=check_run(raw);assert accounting['passed']
        metadata=json.loads((raw/'metadata.json').read_text());row=metadata['loads'][0];lid=row['id']
        for capture in json.loads((run/label/'outputs.json').read_text()):
            assert capture['outputs']==[x[:8] for x in cases[lid]['reference_outputs']]
        trace=json.loads((raw/(lid+'.trace.json')).read_text())
        host,launches=analyze(trace)
        assert host['host_launch_api_count']==row['kernel_launch_api_count']
        kernels=[e for e in trace['traceEvents'] if e.get('cat')=='kernel' and e.get('ph')=='X']
        symbols={name:dict(calls=sum(e['name']==name for e in kernels),duration_us=sum(e['dur'] for e in kernels if e['name']==name)) for name in ('_rotary_kernel','_gelu')}
        results[label]=dict(accounting=accounting,host=host,source_symbol_counts=symbols)
        (out/(label+'-launches.json')).write_text(json.dumps(launches,indent=2)+'\n')
    result=dict(archive=str(args.archive.resolve()),archive_sha256=sha(args.archive.read_bytes()),
                original_files_sha256=files,tracked_source_files_verified=len(source_matches),
                measurements_verified=len(measurements),same=sum(x['same'] for x in measurements),
                total=sum(x['total'] for x in measurements),profiles=results,
                limitations=['Model SHA256 is preserved from server; weights were not independently loaded or recomputed locally.',
                             'Original summary exited 1; acquisition and accounting exited 0. Original manifest is unchanged.',
                             'Source symbols are a separate observation, not native module attribution.'])
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('original_files_sha256','profiles')},indent=2))


if __name__=='__main__':
    main()
