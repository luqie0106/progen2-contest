"""CPU-only verification of a returned extended-check archive."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_add_experiment.extended_check import SHAPES, OFFSETS, FAMILIES, CANARY, generate_bits


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def analyze(path):
    import torch
    with tarfile.open(path) as archive:
        def read(suffix):
            hits = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('/result/' + suffix)]
            if len(hits) != 1:
                raise ValueError('Missing/ambiguous extended file: ' + suffix)
            return archive.extractfile(hits[0]).read()
        result = json.loads(read('result.json'))
        if result['status'] != 'completed' or result['mode'] != 'extended' or result['variant'] != 'nan-right':
            raise ValueError('Incomplete/incorrect extended run')
        files = read('files.json')
        if digest(files) != result['files_manifest_sha256']:
            raise ValueError('File manifest hash mismatch')
        entries = json.loads(files)
        if len({entry['path'] for entry in entries}) != len(entries):
            raise ValueError('Duplicate manifest paths')
        for entry in entries:
            p = PurePosixPath(entry['path'])
            if p.is_absolute() or '..' in p.parts or digest(read(entry['path'])) != entry['sha256']:
                raise ValueError('Manifest file hash/path mismatch')
        for name, expected in result['provenance']['source_sha256'].items():
            data = subprocess.check_output(['git', 'show', result['provenance']['commit'] + ':' + name], cwd=ROOT)
            if digest(data) != expected:
                raise ValueError('Source identity mismatch: ' + name)
        cases = result['cases']
        expected_keys = [(list(shape), family, list(offset)) for shape in SHAPES for family in FAMILIES for offset in OFFSETS]
        if len(cases) != 60 or [(c['shape'], c['family'], c['requested_offsets']) for c in cases] != expected_keys:
            raise ValueError('Case coverage/order mismatch')
        for index, case in enumerate(cases):
            prefix = f'case-{index:03d}/'
            if json.loads(read(prefix + 'case.json')) != case:
                raise ValueError('Case summary differs from result')
            if not case['passed'] or not case['numeric']['bitwise_equal'] or not all(case['storage_unchanged']):
                raise ValueError('Case acceptance failed')
            if not case['artifact_gate']['passed'] or not all(case['artifact_gate']['checks'].values()):
                raise ValueError('Compiled artifact gate failed')
            if len(case['repeat_checks']) != result['repeats'] - 1 or result['repeats'] < 3 or any(
                    not m['bitwise_equal'] for repeat in case['repeat_checks'] for m in repeat.values()):
                raise ValueError('Insufficient/failed repeatability checks')
            payload = read(prefix + 'inputs.pt')
            outputs = read(prefix + 'outputs.pt')
            if digest(payload) != case['inputs_sha256'] or digest(outputs) != case['outputs_sha256']:
                raise ValueError('Tensor payload hash mismatch')
            inputs = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
            out = torch.load(io.BytesIO(outputs), map_location='cpu', weights_only=True)
            if not torch.equal(out['candidate_y_bits'], out['native_y_bits']):
                raise ValueError('Serialized outputs fail independent bit comparison')
            n = inputs['a'].numel()
            generated = generate_bits(torch, n, case['family'], case['seed'])
            for col, name in enumerate(('a', 'm', 'x')):
                tensor = inputs[name]
                if (list(tensor.shape) != case['shape'] or tensor.storage_offset() != case['requested_offsets'][col]
                        or list(tensor.stride()) != case['inputs'][col]['stride'] or not tensor.is_contiguous()):
                    raise ValueError('Saved input layout mismatch')
                if not torch.equal(tensor.view(torch.int32).flatten(), generated[col]):
                    raise ValueError('Saved input differs from deterministic integer generator')
                full = tensor.view(torch.int32).as_strided((tensor.untyped_storage().nbytes() // 4,), (1,), 0)
                offset = tensor.storage_offset()
                if not bool(torch.all(full[:offset] == CANARY)) or not bool(torch.all(full[offset + n:] == CANARY)):
                    raise ValueError('Saved input guard mismatch')
        return {'status': 'offline_checks_passed', 'archive_sha256': digest(Path(path).read_bytes()),
                'run_commit': result['provenance']['commit'], 'verified_cases': len(cases),
                'verified_source_files': len(result['provenance']['source_sha256']),
                'verified_files': len(entries), 'variant': result['variant'],
                'decision': 'NEED MORE EVIDENCE: synthetic tests only; real input and timing pending'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.archive)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
