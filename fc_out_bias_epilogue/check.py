"""Offline verification of real fc_out tensors, event timings and full Tokens."""
import argparse
import hashlib
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from fc_out_bias_epilogue.probe import BATCHES, decide, device_nodes
from fc_out_bias_epilogue.run import POLICY, read, summarize
from long_kv_attention.run_screen import stage_check


def check(run):
    if (run/'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Run failed; inspect failure.txt and the printed child log')
    if read(run/'policy.json') != POLICY:
        raise ValueError('Frozen policy differs')
    for name, digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    import torch
    local = read(run/'local.json')
    for batch in BATCHES:
        outputs = torch.load(run/f'b{batch}-outputs.pt', map_location='cpu', weights_only=True)
        row = next(r for r in local['rows'] if r['batch'] == batch)
        if any(len(outputs[n]) != 81 for n in ('A', 'B', 'B_after_replays')):
            raise ValueError('Incomplete 27-layer output rotation')
        passed = []
        for index, (a, b, replay) in enumerate(zip(outputs['A'], outputs['B'], outputs['B_after_replays'])):
            valid = (a.dtype == b.dtype == torch.float32 and tuple(a.shape) == (batch,1,1536)
                     and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                     and bool(torch.allclose(a, b, rtol=1e-4, atol=1e-5)))
            if row['numerical'][index]['passed'] != valid or not torch.equal(b, replay):
                raise ValueError('Raw numerical or replay stability mismatch')
            passed.append(valid)
        if all(passed) != row['numerical_pass'] or not row['stable']:
            raise ValueError('Local numerical summary mismatch')
        for name in ('A', 'B'):
            samples = row['samples_us'][name]
            if len(samples) != 20 or any(not math.isfinite(x) or x <= 0 for x in samples):
                raise ValueError('Invalid raw event timings')
            if statistics.median(samples) != row['median_us'][name]:
                raise ValueError('Local median mismatch')
            node = row['graph'][name]
            if node['total'] != len(node['node_types']) or node['kernels'] != node['node_types'].count(0):
                raise ValueError('Raw Graph node summary mismatch')
        graph_pass = (row['graph']['B']['kernels'] == 81 and row['graph']['B']['memcpy'] == 0
                      and row['graph']['B']['node_types'].count(2) == 0
                      and all(n['child_graphs'] == 0 for n in row['graph'].values())
                      and device_nodes(row['graph']['A']) > device_nodes(row['graph']['B'])
                      and all(t.is_contiguous() for t in outputs['B']))
        if graph_pass != row['graph_pass']:
            raise ValueError('Fusion graph gate mismatch')
    decision = decide(local['rows'])
    if any(local[k] != value for k, value in decision.items()):
        raise ValueError('Local dispatch decision mismatch')
    report = read(run/'report.json')
    if local['status'] != 'LOCAL_PASS':
        if report['decision'] != local['status'] or report['stage'] != 'local':
            raise ValueError('Expected local stop')
        print('OFFLINE_CHECK_PASS', report['decision'], 'candidate full Token/generation NOT_RUN')
        return
    batches = read(run/'dispatch.json')['batches']
    if batches != local['eligible_batches']:
        raise ValueError('Unexpected Batch dispatch')
    cases = read(run/'cases.json')['loads']
    for stage in ('tokens-A', 'tokens-B'):
        stage_check(run/stage, 'tokens', 'candidate', cases)
    a, b = (read(run/stage/'lifecycle.json') for stage in ('tokens-A', 'tokens-B'))
    if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
        raise ValueError('Lifecycle mismatch')
    raws = {}
    for stages, label in [(POLICY['screen'], 'screen'), (POLICY['confirmation'], 'confirmation')]:
        for stage in stages:
            raws[stage] = stage_check(run/stage, 'bench', 'candidate', cases)
        summary = summarize(raws, stages, batches)
        saved = read(run/(label+'.json'))
        for key, value in summary.items():
            if isinstance(value, float):
                if not math.isclose(saved[key], value, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError('Generation summary mismatch: '+key)
            elif saved[key] != value:
                raise ValueError('Generation summary mismatch: '+key)
        expected = (('PERFORMANCE_CANDIDATE' if label == 'confirmation' else 'POSITIVE_SCREEN')
                    if summary['positive'] else 'NO_GAIN')
        if saved['decision'] != expected:
            raise ValueError('Generation decision mismatch')
        if not summary['positive']:
            break
    if saved != report:
        raise ValueError('Final report mismatch')
    print('OFFLINE_CHECK_PASS', report['decision'], 'full public Token exact; diagnostic timings')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    check(args.run)
