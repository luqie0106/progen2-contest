"""Offline audit of committed evidence; no torch import or device access."""
import collections
import hashlib
import io
import json
from pathlib import Path
import subprocess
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
    out['profiles'][str(batch)] = {'trace': member.name, 'trace_sha256': hashlib.sha256(archive.extractfile(member).read()).hexdigest(),
                                 'operators': stats, 'timeline': p['timeline'],
                                 'module_rows': [x for x in p['category_self'] if x['group'] in ('LayerNorm', 'ProGenBlock')],
                                 'normalization': p['normalization']}
ROOT.joinpath('evidence_analysis.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({b: p['operators'] for b, p in out['profiles'].items()}, indent=2))
