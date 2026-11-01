"""Review capture/replay offline; nan-right additionally needs CPU Torch for prior evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def validate_replay_variant(result):
    variant = result.get('variant', 'original')
    if variant not in ('original', 'nan-right') or result['artifact_gate'].get('variant', 'original') != variant:
        raise ValueError('Replay/artifact variant mismatch')
    if variant == 'nan-right':
        proof = result.get('extended_evidence', {})
        if proof.get('status') != 'verified' or proof.get('variant') != variant or proof.get('verified_cases') != 60:
            raise ValueError('Missing completed extended-evidence proof')
        if proof.get('kernel_sha256') != result['provenance']['source_sha256']['residual_add_experiment/kernel.py']:
            raise ValueError('Extended-tested Kernel differs from replay Kernel')
    return variant


def review(capture, replay, extended_archive=None):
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
    variant = validate_replay_variant(r)
    if variant == 'nan-right':
        if extended_archive is None:
            raise ValueError('Extended archive is required for independent nan-right evidence verification')
        from residual_add_experiment.replay_evidence import verify
        verified = verify(extended_archive, r['provenance']['source_sha256'], r['environment'])
        if verified != r['extended_evidence']:
            raise ValueError('Stored extended proof differs from independent verification')
        import torch
        if sha(replay / 'output_bits.pt') != r['output_bits_sha256']:
            raise ValueError('Saved real-output tensor hash mismatch')
        outputs = torch.load(replay / 'output_bits.pt', map_location='cpu', weights_only=True)
        captured = torch.load(capture / 'capture.pt', map_location='cpu', weights_only=True)
        if any(t.dtype != torch.int32 or list(t.shape) != c['tensors']['y']['shape'] for t in outputs.values()):
            raise ValueError('Saved real-output dtype/shape mismatch')
        if not torch.equal(outputs['native_y_bits'], outputs['candidate_y_bits']):
            raise ValueError('Saved real-output tensors differ bitwise')
        if not torch.equal(outputs['native_y_bits'], captured['y'].contiguous().view(torch.int32)):
            raise ValueError('Saved real-output reference differs from original live capture')
    for name, expected in r['artifact_gate']['files_sha256'].items():
        if Path(name).name != name or sha(replay / 'compiled' / name) != expected:
            raise ValueError('Compiled file hash mismatch')
    for metrics in [*r['numeric'].values(), *r['inputs_unchanged'].values(), r['post_timing_candidate']]:
        if not metrics['bitwise_equal']:
            raise ValueError('Bitwise comparison failed')
    if 'post_timing_reference' in r and not r['post_timing_reference']['bitwise_equal']:
        raise ValueError('Post-timing native reference changed')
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
    config = r.get('timing_config')
    if config is not None and (blocks != list(range(config['blocks'])) or len(r['samples']) != config['blocks'] * 4):
        raise ValueError('Timing blocks do not match recorded configuration')
    for block in blocks:
        rows = [s for s in r['samples'] if s['block'] == block]
        if sorted(s['stage'] for s in rows) != ['A1', 'A2', 'B1', 'B2']:
            raise ValueError('Incomplete ABBA block')
        pair = {'block': block}
        for label in ('A', 'B'):
            selected = [s for s in rows if s['stage'].startswith(label)]
            host = [t for s in selected for t in s['synchronized_host_us']]
            if config is not None and any(len(s['synchronized_host_us']) != config['iterations'] for s in selected):
                raise ValueError('Host timing sample count mismatch')
            if not host or any(t <= 0 for t in host):
                raise ValueError('Missing or nonpositive host samples')
            pair[label + '_host_mean_us'] = statistics.mean(host)
            pair[label + '_host_median_us'] = statistics.median(host)
            pair[label + '_host_stdev_us'] = statistics.stdev(host) if len(host) > 1 else 0
            pair[label + '_event_mean_us'] = statistics.mean(s['stream_event_us_per_call'] for s in selected)
            if pair[label + '_event_mean_us'] <= 0:
                raise ValueError('Nonpositive event timing')
        pair['host_B_over_A'] = pair['B_host_mean_us'] / pair['A_host_mean_us']
        pair['event_B_over_A'] = pair['B_event_mean_us'] / pair['A_event_mean_us']
        pairs.append(pair)
    return {'status': 'offline_checks_passed', 'variant': variant, 'pairs': pairs,
            'median_host_B_over_A': statistics.median(p['host_B_over_A'] for p in pairs),
            'median_event_B_over_A': statistics.median(p['event_B_over_A'] for p in pairs),
            'decision': 'NEED MORE EVIDENCE',
            'limits': 'Same-process fixed-input microbenchmark; inspect ISA, timing dispersion, other shapes and full tokens before integration.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--replay', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--extended-evidence', type=Path)
    a = p.parse_args()
    result = review(a.capture, a.replay, a.extended_evidence)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
