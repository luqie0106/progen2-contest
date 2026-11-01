"""Review returned capture/replay files offline using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def review(capture, replay):
    c, r = [json.loads((p / 'result.json').read_text(encoding='utf-8')) for p in (capture, replay)]
    if c['status'] != 'completed' or r['status'] != 'completed':
        raise ValueError('Incomplete/failed runs cannot be accepted')
    if c['mode'] != 'capture' or r['mode'] != 'replay':
        raise ValueError('Incorrect modes')
    if sha(capture / 'capture.pt') != c['capture_sha256'] or c['capture_sha256'] != r['capture_sha256']:
        raise ValueError('Capture hash mismatch')
    if c['provenance']['source_sha256'] != r['provenance']['source_sha256']:
        raise ValueError('Source identity mismatch')
    for key in ('torch', 'hip', 'device', 'torch_config', 'triton', 'env'):
        if c['environment'][key] != r['environment'][key]:
            raise ValueError('Runtime identity mismatch')
    if not c['token_equal'] or not c['live_reconstruction']['bitwise_equal']:
        raise ValueError('Live capture acceptance failed')
    if not r['artifact_gate']['passed'] or not all(r['artifact_gate']['checks'].values()):
        raise ValueError('Artifact gate failed')
    for name, expected in r['artifact_gate']['files_sha256'].items():
        if Path(name).name != name or sha(replay / 'compiled' / name) != expected:
            raise ValueError('Compiled file hash mismatch')
    for metrics in [*r['numeric'].values(), *r['inputs_unchanged'].values(), r['post_timing_candidate']]:
        if not metrics['bitwise_equal']:
            raise ValueError('Bitwise comparison failed')
    for name, count in [('reference', 2), ('candidate', 1)]:
        p = r['profiles'][name]
        trace = replay / (name + '.trace.json')
        if sha(trace) != p['trace_sha256']:
            raise ValueError('Trace hash mismatch')
        kernels = [e for e in json.loads(trace.read_text())['traceEvents'] if e.get('cat') == 'kernel']
        if len(kernels) != count or p['kernel_count'] != count:
            raise ValueError('Actual Kernel count mismatch')
    blocks = sorted({s['block'] for s in r['samples']})
    if not blocks:
        raise ValueError('No timing samples')
    pairs = []
    for block in blocks:
        rows = [s for s in r['samples'] if s['block'] == block]
        if sorted(s['stage'] for s in rows) != ['A1', 'A2', 'B1', 'B2']:
            raise ValueError('Incomplete ABBA block')
        pair = {'block': block}
        for label in ('A', 'B'):
            selected = [s for s in rows if s['stage'].startswith(label)]
            host = [t for s in selected for t in s['synchronized_host_us']]
            if not host or any(t <= 0 for t in host):
                raise ValueError('Missing or nonpositive host samples')
            pair[label + '_host_mean_us'] = statistics.mean(host)
            pair[label + '_event_mean_us'] = statistics.mean(s['stream_event_us_per_call'] for s in selected)
            if pair[label + '_event_mean_us'] <= 0:
                raise ValueError('Nonpositive event timing')
        pair['host_B_over_A'] = pair['B_host_mean_us'] / pair['A_host_mean_us']
        pair['event_B_over_A'] = pair['B_event_mean_us'] / pair['A_event_mean_us']
        pairs.append(pair)
    return {'status': 'offline_checks_passed', 'pairs': pairs,
            'median_host_B_over_A': statistics.median(p['host_B_over_A'] for p in pairs),
            'median_event_B_over_A': statistics.median(p['event_B_over_A'] for p in pairs),
            'decision': 'NEED MORE EVIDENCE',
            'limits': 'Same-process fixed-input microbenchmark; inspect ISA, timing dispersion, other shapes and full tokens before integration.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--replay', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    result = review(a.capture, a.replay)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
