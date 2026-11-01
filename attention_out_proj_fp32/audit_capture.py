"""Offline source, Chrome correlation and saved FP32 drift audit (no GPU)."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def correlated_scopes(path):
    events = read(path)['traceEvents']
    scopes = [e for e in events if e.get('cat') == 'user_annotation' and
              (e['name'].startswith('isolated::') or e['name'].startswith('outproj_probe::'))]
    frontend, runtime = defaultdict(list), defaultdict(list)
    for e in events:
        if e.get('cat') == 'cpu_op':
            frontend[e.get('args', {}).get('External id')].append(e)
        if e.get('cat') == 'cuda_runtime':
            runtime[e.get('args', {}).get('correlation')].append(e)
    def contains(scope, e):
        return (scope['pid'], scope['tid']) == (e['pid'], e['tid']) and (
            scope['ts'] <= e['ts'] and e['ts'] + e.get('dur', 0) <= scope['ts'] + scope['dur'] + .01)
    rows = []
    for scope in scopes:
        ops = [e for e in events if e.get('cat') == 'cpu_op' and contains(scope, e)]
        kernels = []
        for e in events:
            if e.get('cat') != 'kernel':
                continue
            args = e.get('args', {})
            parents = frontend[args.get('External id')]
            if len(parents) != 1 or not contains(scope, parents[0]):
                continue
            launches = [v for v in runtime[args.get('correlation')]
                        if v.get('args', {}).get('External id') == args.get('External id')]
            if len(launches) != 1:
                raise ValueError('Kernel launch correlation missing/ambiguous')
            kernels.append(dict(name=e['name'], duration_us=e['dur'],
                                external_id=args['External id'], correlation=args['correlation'],
                                cpu_op=parents[0]['name'], launch=launches[0]['name'],
                                launch_us=launches[0]['dur']))
        allocations = [e['args'] for e in events if e.get('name') == '[memory]' and contains(scope, e)]
        rows.append(dict(scope=scope['name'], cpu_scope_us=scope['dur'],
                         cpu_ops=[dict(name=e['name'], duration_us=e['dur']) for e in ops],
                         kernels=kernels, gpu_kernel_sum_us=sum(k['duration_us'] for k in kernels),
                         memory_events=allocations))
    return dict(file=path.name, scopes=rows,
                all_kernel_count=sum(e.get('cat') == 'kernel' for e in events),
                all_memcpy_events=[e for e in events if 'memcpy' in str(e.get('cat', '')).lower()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    result = dict(purpose='Offline evidence audit; no candidate/GPU execution', source={}, drift=[])
    for mode in ('timing', 'trace'):
        hashes = read(a.run / mode / 'source_sha256.json')
        commit = read(a.run / mode / 'identity.json')['commit']
        names = list(hashes)
        data = subprocess.check_output(['git', '-C', str(ROOT), 'cat-file', '--batch'],
                                       input=''.join(f'{commit}:{n}\n' for n in names).encode())
        offset = 0
        for name in names:
            end = data.index(b'\n', offset)
            header = data[offset:end].split()
            if len(header) != 3 or header[1] != b'blob':
                raise ValueError(f'Source blob missing: {name}')
            size = int(header[2]); blob = data[end+1:end+1+size]; offset = end+size+2
            if hashlib.sha256(blob).hexdigest() != hashes[name]:
                raise ValueError(f'Source mismatch: {name}')
        result['source'][mode] = dict(commit=commit, verified_blobs=len(names))
    result['saved_tensor_layouts'] = []
    for mode in ('timing', 'trace'):
        layouts = {tuple(row['key']): row for row in read(a.run / mode / 'layouts.json')}
        for item in read(a.run / mode / 'sample_inventory.json'):
            payload = torch.load(a.run / mode / item['tensor_file'], map_location='cpu', weights_only=True)
            recorded = layouts[tuple(item['key'])]
            for key, field in (('source', 'source'), ('input', 'merged'), ('weight', 'weight')):
                x, desc = payload[key], recorded[field]
                assert list(x.shape) == desc['shape'] and list(x.stride()) == desc['stride']
                assert str(x.dtype) == desc['dtype'] and x.storage_offset() == desc['offset']
                assert x.untyped_storage().nbytes() == desc['storage_bytes']
                assert bool(x.isfinite().all())
            assert payload['bias'] is None
            shared = payload['source'].untyped_storage().data_ptr() == payload['input'].untyped_storage().data_ptr()
            assert shared == recorded['shares_storage']
            source = payload['source']
            assert torch.equal(source.permute(0, 2, 1, 3).contiguous().view(payload['input'].shape), payload['input'])
            result['saved_tensor_layouts'].append(dict(mode=mode, key=item['key'], verified=True))
    inventory = read(a.run / 'timing/sample_inventory.json')
    expected = read(a.run / 'timing/default_numerical.json')
    for i, item in enumerate(inventory):
        for repeat in range(3):
            path = a.run / 'timing' / f'default_drift_{i:02d}_{repeat}.pt'
            if not path.exists():
                continue
            tensors = torch.load(path, map_location='cpu', weights_only=True)
            ref, obs = tensors['reference'], tensors['observed']
            assert ref.dtype == obs.dtype == torch.float32
            delta = (ref-obs).abs()
            actual = dict(finite=bool(ref.isfinite().all() & obs.isfinite().all()),
                          differing_elements=int((ref.view(torch.int32) != obs.view(torch.int32)).sum()),
                          max_abs=float(delta.max()),
                          max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()))
            recorded = next(r for r in expected if r['key'] == item['key'] and r['repeat'] == repeat)
            if any(actual[k] != recorded[k] for k in actual):
                raise ValueError(f'Saved drift differs from numerical report: {path.name}')
            result['drift'].append(dict(file=path.name, key=item['key'], repeat=repeat, **actual))
    result['traces'] = [correlated_scopes(path) for path in sorted((a.run / 'trace').glob('*.json'))
                        if path.name.startswith(('isolated_', 'load'))]
    lines = (a.run / 'rocblas.trace').read_text().splitlines()
    gemms = []
    for i, line in enumerate(lines, 1):
        fields = line.split(',')
        if fields[:4] == ['rocblas_sgemm', 'T', 'N', '1536'] and fields[5] == '1536':
            gemms.append(dict(line=i, raw=line, logical_M=int(fields[4])))
    result['rocblas_outproj_shape_calls'] = gemms
    result['conclusion'] = 'NEED MORE EVIDENCE'
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(source=result['source'], drift_files_verified=len(result['drift']),
                          trace_files=len(result['traces']), rocblas_calls=len(gemms))))


if __name__ == '__main__':
    main()
