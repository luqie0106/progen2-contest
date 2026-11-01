"""CPU-only verification of a numerical package; never loads the native library."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile

import torch
from protocol import compare, decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    summary = dict(archive=a.archive.name,
                   archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                   comparisons=0, groups=[])
    with tarfile.open(a.archive) as archive:
        members = archive.getnames()
        assert len(members) == len(set(members)), 'Duplicate archive member'
        reports = [n for n in members if n.endswith('/result/report.json')]
        assert len(reports) == 1
        prefix = reports[0].removesuffix('result/report.json')

        def read(name):
            return archive.extractfile(prefix+name).read()

        def tensor(name):
            assert Path(name).name == name
            return torch.load(io.BytesIO(read('result/'+name)), map_location='cpu', weights_only=True)

        r = json.loads(read('result/report.json'))
        assert read('exitcode').strip() == b'0'
        v2 = r.get('schema_version') == 2
        assert r['status'] in ('numerical_failed','reference_unstable','numerical_passed_pending_review') if v2 else r['status']=='complete_isolated_only'
        assert r['build_returncode'] == 0
        if v2:
            process = json.loads(read('process.json'))
            assert process['reviewable_complete'] and r['completed'] and not r['performance_authorized']
            frozen_blob = subprocess.check_output(['git','-C',str(root),'show',f"{r['commit']}:attention_output_projection/frozen_protocol.json"])
            spec = json.loads(frozen_blob)
            assert hashlib.sha256(frozen_blob).hexdigest()==r['protocol_sha256']
            assert r['frozen_samples']==spec['samples'] and r['capture_hashes_verified']
            assert r['compile_options']==spec['compile_options'] and r['source_sha256']==spec['source_sha256']
            for name,sha in r['support_sha256'].items():
                blob = subprocess.check_output(['git','-C',str(root),'show',f"{r['commit']}:attention_output_projection/{name}"])
                assert hashlib.sha256(blob).hexdigest()==sha
        assert not r['timings'] and not r['model_installed']
        assert hashlib.sha256(read('result/decode_gemv.so')).hexdigest() == r['binary_sha256']
        for name, key in [('decode_gemv.hip','source_sha256'), ('run.py','runner_sha256')]:
            blob = subprocess.check_output(['git','-C',str(root),'show',f"{r['commit']}:attention_output_projection/{name}"])
            assert hashlib.sha256(blob).hexdigest() == r[key], 'Source identity mismatch'
        expected = {(load, f'transformer.h.{layer}.attn', 'decode')
                    for load in ('load1_b1_l32_g256','load2_b8_l32_g256',
                                 'load3_b4_l32_g512','load4_b4_l512_g64') for layer in (0,13,26)}
        assert {tuple(v['key']) for v in r['numerical']} == expected
        seen = set()
        indices = {}
        for row in r['numerical']:
            expected_m = 1 if row['key'][0].startswith('load1') else 8 if row['key'][0].startswith('load2') else 4
            assert row['m'] == expected_m and row['variant'] in (-1,0,1)
            key = (tuple(row['key']),row['variant'],row['repeat'])
            assert key not in seen
            seen.add(key)
            index = int(row['output'].split('_')[1])
            assert 0 <= index < 12
            indices.setdefault(index,tuple(row['key']))
            assert indices[index] == tuple(row['key'])
            assert row['output'] == f"output_{index:02d}_{row['variant']}_{row['repeat']}.pt"
            ref, y = tensor(f'reference_{index:02d}.pt'), tensor(row['output'])
            assert ref.dtype == y.dtype == torch.float32
            assert ref.shape == y.shape == (row['m'],1,1536)
            delta = (y-ref).abs()
            recomputed = compare(y,ref) if v2 else dict(finite=bool(y.isfinite().all() & ref.isfinite().all()),
                differing_elements=int((y.view(torch.int32)!=ref.view(torch.int32)).sum()),
                max_abs=float(delta.max()),
                max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()))
            for field in ('finite','differing_elements','max_abs'):
                assert row[field] == recomputed[field], (key,field)
            if v2:
                assert row['max_ulp']==compare(y,ref)['max_ulp']
                sample = next(s for s in spec['samples'] if s['key']==row['key'])
                assert row['input_sha256']==sample['sha256']
            # Diagnostic division may round differently across CPU/HIP; never used for acceptance.
            assert (row['max_rel'] is None and recomputed['max_rel'] is None) or math.isclose(row['max_rel'], recomputed['max_rel'], rel_tol=1e-6, abs_tol=0)
            summary['comparisons'] += 1
        assert len(indices) == len(set(indices.values())) == 12
        for key in expected:
            for variant in (-1,0,1):
                records = [v for v in r['numerical'] if tuple(v['key'])==key and v['variant']==variant]
                assert records and [v['repeat'] for v in records] == list(range(len(records)))
                assert len(records) <= 3
                for v in records[:-1]:
                    assert v['finite'] and v['differing_elements']==0
                assert len(records)==3 or not records[-1]['finite'] or records[-1]['differing_elements']>0
        survivors = []
        for m in (1,4,8):
            for variant in (-1,0,1):
                records = [v for v in r['numerical'] if v['m']==m and v['variant']==variant]
                expected_cases = 6 if m==4 else 3
                passed = sum(v['finite'] and v['differing_elements']==0 for v in records)
                summary['groups'].append(dict(m=m,variant=variant,observations=len(records),
                    bitwise_passed=passed,finite=all(v['finite'] for v in records),
                    max_differing_elements=max(v['differing_elements'] for v in records),
                    max_abs=max((v['max_abs'] for v in records if v['max_abs'] is not None),default=None),
                    max_rel=max((v['max_rel'] for v in records if v['max_rel'] is not None),default=None),
                    max_ulp=max((v['max_ulp'] for v in records if v.get('max_ulp') is not None),default=None)))
                if variant>=0 and len(records)==expected_cases*3 and passed==len(records):
                    survivors.append([m,variant])
        if v2:
            groups = decisions(r['numerical'],spec['samples'],True)
            assert groups==r['groups']
            survivors = [[g['m'],g['variant']] for g in groups if g['survivor']]
            summary['groups_v2'] = groups
        assert survivors == r['survivors']
        summary.update(commit=r['commit'],survivors=survivors,verification='passed',
                       conclusion='No candidate passes strict numerical gate' if not survivors else 'Review survivors')
    a.output.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
