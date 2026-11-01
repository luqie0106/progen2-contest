#!/usr/bin/env python3
"""Offline review of the two explicitly named returned layout runs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

RUNS = ('20261101T011650Z-layout-h11w39iw', '20261101T011708Z-layout-21nnptjh')


def review(repo):
    result = []
    for name in RUNS:
        directory = repo / 'data/fp32-flash-attention' / name
        archive = directory.with_suffix('.tar.gz')
        with tarfile.open(archive) as tar:
            count = 0
            for member in tar.getmembers():
                if member.isfile():
                    relative = Path(member.name).relative_to(name)
                    assert '..' not in relative.parts
                    assert tar.extractfile(member).read() == (directory/relative).read_bytes(), relative
                    count += 1
        assert (directory/'probe_layout.py').read_bytes() == (repo/'experiments/fp32_flash_attention/probe_layout.py').read_bytes()
        status = json.loads((directory/'status.json').read_text())
        assert status['completed'] and status['status'] == 'INCOMPLETE'
        runtime = json.loads((directory/'runtime.json').read_text())
        assert runtime['architecture'] == 'gfx936:sramecc+:xnack-'
        assert runtime['scale_hex'] == '0x1.a20bd60185886p-4'
        assert (runtime['heads'],runtime['head_dim'],runtime['dropout']) == (16,96,0.0)
        assert runtime['default_dtype'] == 'torch.float32'
        ownership = json.loads((directory/'device_ownership.json').read_text())
        assert not ownership['blockers'] and not ownership['errors']
        hashes = json.loads((directory/'source_hashes.json').read_text())
        for path,digest in hashes.items():
            assert hashlib.sha256((repo/path).read_bytes()).hexdigest() == digest, path
        rows = [json.loads(line) for line in (directory/'layouts.jsonl').read_text().splitlines()]
        assert len(rows) == 31
        coverage = []
        for row in rows:
            b,h,q,d = row['q']['shape']
            k = row['kv_len']
            assert b in (1,4,8) and h == 16 and d == 96
            assert row['k']['shape'] == row['v']['shape'] == [b,16,k,96]
            assert row['output']['shape'] == [b,16,q,96]
            assert not row['attention_mask'] and not row['head_mask'] and not row['attention_weights_returned']
            assert row['output_finite'] and row['is_causal'] == (q > 1)
            assert row['all_kv_visible'] == (q == 1)
            assert row['q']['storage_offset'] == row['k']['storage_offset'] == 0
            assert all(row[t]['dtype']=='torch.float32' for t in ('q','k','v','output'))
            if q > 1:
                assert q == k and q in (32,512)
                assert row['q']['stride'] == row['k']['stride'] == [q*1536,96,1536,1]
                assert row['v']['stride'] == [q*4608,96,4608,1]
                assert row['v']['storage_offset'] == 1536
                assert row['output']['stride'] == [q*1536,q*96,96,1]
            else:
                assert row['q']['stride'] == [1536,96,1536,1]
                assert row['k']['stride'] == row['v']['stride'] == [16*k*96,k*96,96,1]
                assert row['v']['storage_offset'] == 0
                assert row['output']['stride'] == [1536,96,96,1]
            coverage.append((b,q,k))
        expected = [(b,q,q) for b in (1,4,8) for q in (32,512)]
        expected += [(b,1,k) for b in (1,4,8) for k in (33,513,32,64,128,256,512,544)]
        expected += [(4,1,575)]
        assert sorted(coverage) == sorted(expected)
        result.append(dict(run=name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                           archived_files=count,source_files_checked=len(hashes),layout_records=31,
                           completed=True,runtime=runtime,coverage=coverage))
    first = repo/'data/fp32-flash-attention'/RUNS[0]
    second = repo/'data/fp32-flash-attention'/RUNS[1]
    assert (first/'layouts.jsonl').read_bytes() == (second/'layouts.jsonl').read_bytes()
    return dict(status='INCOMPLETE',stage1_complete=True,operator_correctness_tested=False,
                timing_tested=False,identical_layout_records=True,runs=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(review(args.repo.resolve()),indent=2))
