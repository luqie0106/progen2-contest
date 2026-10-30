"""Validate and summarize original formal records without changing them."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
cases = [('load1_b1_l32_g256',1,32,256),('load2_b8_l32_g256',8,32,256),
         ('load3_b4_l32_g512',4,32,512),('load4_b4_l512_g64',4,512,64)]
groups = ('A1','B1','B2','A2')
records = {}
hashes = []
with tarfile.open(args.archive) as archive:
    members = archive.getmembers()
    roots = {m.name.split('/')[0] for m in members}
    assert len(roots)==1
    root = next(iter(roots))

    def read(relative):
        name = root+'/'+relative
        data = archive.extractfile(name).read()
        hashes.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)))
        return data.decode('utf-8')

    commit = read('commit.txt').strip()
    assert commit=='084dc76a8fe218493c317784cdb81162d9cb38e3'
    configuration = dict(line.split('=',1) for line in read('configuration.txt').splitlines())
    assert configuration==dict(candidate='custom-gelu',dtype='float32',order='A1,B1,B2,A2',entry='run_recorded_test.sh',warmup='1',repeat='1')
    assert read('git-status.txt').splitlines()==['## feat/mlp-optimization...origin/feat/mlp-optimization','?? checkpoints']
    for group in groups:
        record = json.loads(read(group+'/result.json'))
        meta = read(group+'/metadata.txt')
        log = read(group+'/run.log')
        target = 'baseline' if group.startswith('A') else 'mlp_fusion'
        assert 'target='+target+'\n' in meta and commit+'\n' in meta and 'exit_code=0\n' in meta
        assert record['purpose']=='contest_test_record'
        assert Path(record['submission']).name==target
        assert (record['torch'],record['hip'],record['device'])==('2.4.1','6.1.25065','BW')
        assert record['all_public_references_exact'] is True
        assert 'ENVIRONMENT_CHECK_PASSED' in log
        assert 'PUBLIC_INTERFACE_TEST_PASSED (100% match with the public FP32 reference)' in log
        assert len(record['loads'])==4
        for row,(key,b,l,g) in zip(record['loads'],cases):
            assert (row['load_id'],row['batch_size'],row['prefix_tokens'],row['new_tokens'])==(key,b,l,g)
            assert row['same']==row['total']==b*g and row['exact_match'] is True
            assert row['consistency_rate']==1.0
            assert math.isfinite(row['time_s']) and row['time_s']>0
            assert f'[{key}] warmup: B={b}, L={l}, G={g}' in log
            matches = re.findall(re.escape('['+key+']')+r' time=([0-9.]+)s, same=(\d+)/(\d+)',log)
            assert len(matches)==1
            assert abs(float(matches[0][0])-row['time_s'])<=0.000051
            assert int(matches[0][1])==int(matches[0][2])==b*g
        records[group]=record

rows=[]
for i,(key,b,l,g) in enumerate(cases):
    times={group:records[group]['loads'][i]['time_s'] for group in groups}
    rows.append(dict(load_id=key,times_s=times,
        B1_vs_A1_time_reduction_pct=100*(1-times['B1']/times['A1']),
        B2_vs_A2_time_reduction_pct=100*(1-times['B2']/times['A2']),
        B1_vs_A1_speedup=times['A1']/times['B1'],
        B2_vs_A2_speedup=times['A2']/times['B2'],
        A2_vs_A1_time_change_pct=100*(times['A2']/times['A1']-1)))
summary=dict(status='validated_formal_records',git_commit=commit,
             archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
             configuration=configuration,measured_calls=16,loads=rows,evidence_files=hashes)
(args.output/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in rows:print(row)
