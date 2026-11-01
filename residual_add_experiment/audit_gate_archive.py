"""Reassess archived target IR offline without importing torch or running a kernel."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_add_experiment.common import sha, write
from residual_add_experiment.run import artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with tarfile.open(args.archive) as archive:
        def read(suffix):
            matches = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError('Missing/ambiguous archive entry: ' + suffix)
            return archive.extractfile(matches[0]).read()
        replay = json.loads(read('/replay/result.json'))
        capture = json.loads(read('/capture/result.json'))
        old_gate = json.loads(read('/compiled/gate.json'))
        import hashlib
        for name, digest in old_gate['files_sha256'].items():
            if Path(name).name != name or hashlib.sha256(read('/compiled/' + name)).hexdigest() != digest:
                raise ValueError('Artifact hash mismatch')
        if replay['capture_sha256'] != capture['capture_sha256']:
            raise ValueError('Capture link mismatch')
        md = json.loads(read('/compiled/metadata.json'))
        asm = {name: read('/compiled/kernel.' + name).decode() for name in ('llir', 'amdgcn')}
        gate = artifacts(SimpleNamespace(metadata=md, asm=asm), args.out)
        write(args.out / 'review.json', {'archive_sha256': sha(args.archive),
              'run_commit': replay['provenance']['commit'], 'artifact_hashes_verified': True,
              'original_status': replay['status'], 'original_numeric': replay['numeric'],
              'reassessed_artifact_gate': gate,
              'decision': 'NO-GO for timing: edge_0 bitwise failure remains; exact nonfinite bit mismatch needs diagnostic',
              'scope': 'Offline artifact reassessment only; original evidence is unchanged'})
    print(args.out / 'review.json')


if __name__ == '__main__':
    main()
