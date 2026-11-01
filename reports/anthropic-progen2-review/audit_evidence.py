"""Read saved evidence only; no torch import, inference, extraction or source writes."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ANTHROPIC = Path('/Users/hualaiwu/Documents/uplifting-biomolecular-modeling')
PIN = 'f4f62fa6592ae4938d49b1757bea0cfeff9f468e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd).decode().strip()


def main():
    assert git('rev-parse', 'HEAD', cwd=ANTHROPIC) == PIN
    assert not git('status', '--porcelain', cwd=ANTHROPIC)
    result = {'anthropic_commit': PIN, 'competition_source_commit': git('rev-parse', 'integration/fp32-optimized'),
              'method': 'Raw CPU event counts may include nested overload ranges. Launch rows reuse existing report; no new module attribution.',
              'current_profiles': {}, 'historical_csv_checks': [], 'historical_layouts': []}
    archive = ROOT / 'reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz'
    result['current_archive_sha256'] = sha(archive.read_bytes())
    names = ['aten::arange', 'aten::argmax', 'aten::index_select', 'aten::item',
             'aten::_local_scalar_dense', 'aten::cumsum', 'aten::multinomial', 'aten::cat']
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.name.endswith(('.trace.json', 'metadata.json')):
                continue
            label = 'B1' if '/profile-B1/' in member.name else 'B8'
            row = result['current_profiles'].setdefault(label, {})
            raw = tar.extractfile(member).read()
            d = json.loads(raw)
            if member.name.endswith('metadata.json'):
                assert d['git_commit'] == '11e27f85bf3e64202c0e3772bf19571eae762a28'
                row['identity'] = {k: d[k] for k in ('git_commit', 'git_branch', 'torch', 'hip', 'device', 'submission')}
                load = d['loads'][0]
                row['window'] = {k: load[k] for k in ('id', 'profile_new_tokens', 'scope', 'same', 'total', 'profiled_wall_time_s', 'unprofiled_wall_time_s')}
            else:
                events = d['traceEvents']
                counts = Counter(e.get('name') for e in events if e.get('cat') == 'cpu_op')
                row['raw_cpu_op_ranges'] = {n: counts[n] for n in names}
                row['runtime_sync_counts'] = dict(Counter(e.get('name') for e in events if e.get('cat') in ('cuda_runtime', 'hip_runtime') and 'Synchronize' in e.get('name', '')))
                row['device_copy_kinds'] = dict(Counter(e.get('name') for e in events if e.get('cat') == 'gpu_memcpy'))
                row['trace_member'] = member.name
                row['trace_sha256'] = sha(raw)
                launches = json.loads((ROOT / f'reports/fp32-current-evidence/profile-{label}-launches.json').read_text())
                row['existing_launch_rows'] = {n: {'count': sum(x['operator'] == n for x in launches),
                                                 'kernel_duration_sum_us': sum(x['kernel_duration_sum_us'] for x in launches if x['operator'] == n)} for n in names}
                assert counts['aten::argmax'] == 8
                assert counts['aten::item'] == counts['aten::_local_scalar_dense'] == counts['aten::multinomial'] == 0
    kv = json.loads((ROOT / 'data/decode-bubble-analysis/kv-results.json').read_text())
    for source in kv['sources']:
        path = Path(source['path'])
        raw = path.read_bytes()
        assert sha(raw) == source['sha256']
        counts = {r['name']: int(r['calls']) for r in csv.DictReader(io.StringIO(raw.decode()))}
        variant = path.parents[1].name
        saved = kv['profiles'][variant]['ops']
        for name, values in saved.items():
            assert counts.get(name, 0) == values['calls'], (variant, name)
        result['historical_csv_checks'].append({'path': str(path.relative_to(ROOT)), 'sha256': sha(raw), 'all_saved_op_counts_match': True})
    for layout in kv['layouts']:
        original = Path(layout['trace']).parent / 'result.json'
        raw = original.read_bytes()
        record = json.loads(raw)
        assert record['source']['commit'] == 'b4d2a6c3bab76a367529613edf93c5e291b8b81e'
        sample = next(s for s in record['samples'] if s['decode_step'] == layout['step'])
        assert sample['key'] == layout['key'] and sample['value'] == layout['value']
        row = {k: layout[k] for k in ('variant', 'load', 'step', 'key', 'value', 'trace')}
        row.update(original_result=str(original.relative_to(ROOT)), original_sha256=sha(raw), geometry_matches_original=True)
        result['historical_layouts'].append(row)
    historical = 'submission/kv_static/kv_static_model/modeling_progen.py'
    a = subprocess.check_output(['git', 'show', f'47214c6:{historical}'], cwd=ROOT)
    b = subprocess.check_output(['git', 'show', f'b4d2a6c:{historical}'], cwd=ROOT)
    assert a == b
    result['historical_kv_source_identical'] = {'commits': [git('rev-parse', '47214c6'), git('rev-parse', 'b4d2a6c')], 'path': historical, 'sha256': sha(a)}
    (OUT / 'offline_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('PASS: two saved current traces; four historical CSV counts/hashes; 24 saved layouts; historical KV source identity. No model execution.')


if __name__ == '__main__':
    main()
