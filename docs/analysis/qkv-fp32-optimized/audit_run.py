#!/usr/bin/env python3
"""Audit original archive bytes, committed source and stdout/JSON correspondence."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SESSION = HERE/'original/session.Rg7mkN'
RUN = SESSION/'abba-0pl0erlo'
ARCHIVE = HERE/'artifacts/session.Rg7mkN.tar.gz'
EXPECTED_ARCHIVE_SHA256 = 'aecbabc95270e1fa6c3fb980f0737354068d88b7ae461ffba9abae2eb9dea83f'


def read(path):
    return json.loads(path.read_text())


def main():
    archive_hash=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert archive_hash==EXPECTED_ARCHIVE_SHA256
    original_files=[]
    with tarfile.open(ARCHIVE) as archive:
        for item in archive.getmembers():
            assert item.isfile() or item.isdir()
            if item.isfile():
                local=HERE/'original'/item.name
                assert local.resolve().is_relative_to((HERE/'original').resolve())
                assert local.read_bytes()==archive.extractfile(item).read(),item.name
                original_files.append(item.name)
    manifest=read(RUN/'manifest.json'); commit=manifest['git_commit']
    assert manifest['source_sha256']==manifest['source_sha256_after']
    for name,digest in manifest['source_sha256'].items():
        contents=subprocess.check_output(['git','-C',str(ROOT),'show',f'{commit}:{name}'])
        assert hashlib.sha256(contents).hexdigest()==digest,name
    tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-rz','--name-only',commit]).decode().split('\0')
    missing=sorted(set(filter(None,tracked))-manifest['source_sha256'].keys())
    assert len(missing)==3 and all(Path(p).suffix in ('.pdf','.docx') for p in missing)
    # The collector's quoted non-ASCII names skip these three documents, not executable sources.
    assert all(p['exit_code']==0 for p in manifest['processes'])
    assert (SESSION/'runner-exit-code.txt').read_text().strip()=='0'
    assert (RUN/'exit-code.txt').read_text().strip()=='0'
    assert not (SESSION/'runner.stderr').read_text()
    raw_same=raw_total=0; stages={}
    begin_re=re.compile(r'^MEASURE_BEGIN pid=(\d+) load=(\S+) iteration=(\d+) utc=(\S+)$',re.M)
    end_re=re.compile(r'^MEASURE_END pid=(\d+) load=(\S+) iteration=(\d+) utc=(\S+) time_s=([\d.]+)$',re.M)
    summary_re=re.compile(r'^\[(\S+)\] run (\d+): ([\d.]+)s, same=(\d+)/(\d+), consistency=100.00%$',re.M)
    for stage in ('A1','B1','B2','A2'):
        runtime=read(RUN/stage/'runtime.json')
        log=(RUN/(stage+'.stdout')).read_text()
        embedded=[json.loads(line.split('=',1)[1]) for line in log.splitlines() if line.startswith('OBSERVED_RUNTIME=')]
        assert embedded==[runtime],stage
        raw=list((RUN/stage/'raw').glob('*/result.json')); assert len(raw)==1
        data=read(raw[0]); assert data['solution_metadata']==runtime['metadata']
        runs={(l['load_id'],r['iteration']):r for l in data['loads'] for r in l['runs']}
        assert len(runs)==20 and len(begin_re.findall(log))==len(end_re.findall(log))==len(summary_re.findall(log))==20
        logged=set()
        for pid,load,iteration,utc,elapsed in end_re.findall(log):
            key=(load,int(iteration)); assert key not in logged; logged.add(key)
            r=runs[key]
            assert int(pid)==r['pid']==runtime['pid']
            assert abs(float(elapsed)-r['time_s'])<1e-9
        summaries=set()
        for load,iteration,elapsed,same,total in summary_re.findall(log):
            key=(load,int(iteration)); assert key not in summaries; summaries.add(key)
            r=runs[key]
            assert abs(float(elapsed)-r['time_s'])<1e-6
            assert int(same)==int(total)==r['same']==r['total']
            raw_same+=r['same']; raw_total+=r['total']
        stages[stage]=dict(pid=runtime['pid'],measurements=len(runs),stdout_json_match=True)
    assert raw_same==raw_total==92160
    result=dict(status='passed',archive_sha256=archive_hash,original_files_verified=len(original_files),
                runtime_commit=commit,source_hashes_verified=len(manifest['source_sha256']),
                unrecorded_tracked_paths=missing,
                coverage_note='Three quoted non-ASCII document paths omitted by acquisition; all tracked runtime code recorded and matched the exact Git commit.',
                all_process_exit_codes_zero=True,stages=stages,matching_positions=raw_same,total_positions=raw_total)
    (HERE/'audit/provenance-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
