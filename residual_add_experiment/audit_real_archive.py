"""Offline source, tensor, trace and timing audit; never runs a GPU kernel."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_add_experiment.common import sha, write
from residual_add_experiment.review import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--extended-evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New audit directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw_root = (args.out / 'raw').resolve()
    with tarfile.open(args.archive) as archive:
        members = archive.getmembers()
        capture = [m for m in members if m.isfile() and m.name.endswith('/capture/result.json')]
        if len(capture) != 1:
            raise ValueError('Missing/ambiguous capture')
        prefix = str(Path(capture[0].name).parent.parent)
        for member in members:
            if not member.isfile():
                if not member.isdir():
                    raise ValueError('Unsupported archive entry')
                continue
            target = (raw_root / member.name).resolve()
            if not target.is_relative_to(raw_root):
                raise ValueError('Archive path escapes output')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    run = raw_root / prefix
    provenance = {}
    for phase in ('capture', 'replay'):
        result = json.loads((run / phase / 'result.json').read_text())
        for filename, digest in result['provenance']['source_sha256'].items():
            data = subprocess.check_output(['git', 'show', result['provenance']['commit'] + ':' + filename], cwd=ROOT)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError('Recorded source mismatch: ' + filename)
        provenance[phase] = {'commit': result['provenance']['commit'],
                             'verified_sources': len(result['provenance']['source_sha256'])}
    checked = review(run / 'capture', run / 'replay', args.extended_evidence)
    original = json.loads((run / 'offline-review.json').read_text())
    for field in ('median_host_B_over_A', 'median_event_B_over_A'):
        if not math.isclose(checked[field], original[field], rel_tol=1e-12):
            raise ValueError('Independent timing summary differs from server')
    traces = {}
    for name in ('reference', 'candidate'):
        events = json.loads((run / 'replay' / (name + '.trace.json')).read_text())['traceEvents']
        kernels = [e for e in events if e.get('cat') == 'kernel']
        memory = [e['args'] for e in events if e.get('name') == '[memory]']
        positive = [e for e in memory if e['Bytes'] > 0]
        traces[name] = {'kernels': len(kernels), 'kernel_names': [e['name'] for e in kernels],
                        'profiled_kernel_us': sum(e['dur'] for e in kernels),
                        'positive_allocation_events': len(positive), 'positive_allocation_bytes': sum(e['Bytes'] for e in positive),
                        'raw_memory_events': memory,
                        'scope': 'One post-timing profiled invocation; allocator events are not HBM traffic or reserved-memory savings'}
    all_host_slower = all(p['host_B_over_A'] > 1 for p in checked['pairs'])
    all_event_slower = all(p['event_B_over_A'] > 1 for p in checked['pairs'])
    output = {'archive_sha256': sha(args.archive), 'provenance': provenance, 'independent_review': checked,
              'mean_A_host_us': statistics.mean(p['A_host_mean_us'] for p in checked['pairs']),
              'mean_B_host_us': statistics.mean(p['B_host_mean_us'] for p in checked['pairs']),
              'mean_A_event_us': statistics.mean(p['A_event_mean_us'] for p in checked['pairs']),
              'mean_B_event_us': statistics.mean(p['B_event_mean_us'] for p in checked['pairs']),
              'all_five_blocks_host_slower': all_host_slower, 'all_five_blocks_event_slower': all_event_slower,
              'diagnostic_traces': traces,
              'decision': ('NO-GO: current real-input candidate call path is slower; stop broader experiments' if
                           all_host_slower and all_event_slower else 'NEED MORE EVIDENCE'),
              'limits': 'One shape, one process, same-process blocks; no full-model latency or token acceptance.'}
    write(args.out / 'review.json', output)
    print(json.dumps({k: v for k, v in output.items() if k not in ('independent_review', 'diagnostic_traces')}, indent=2))


if __name__ == '__main__':
    main()
