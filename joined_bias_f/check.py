"""Offline recomputation of this run's raw timings, Token and Graph evidence."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from joined_bias_f.probe import local_decision
from joined_bias_f.run import POLICY, read, summarize
from long_kv_attention.run_screen import stage_check


def check(run):
    if (run/'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Run failed; inspect failure.txt and stage logs')
    if read(run/'policy.json') != POLICY:
        raise ValueError('Unexpected frozen policy')
    for name, digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    result = read(run/'local.json')
    if [row['batch'] for row in result['rows']] != [1, 4, 8]:
        raise ValueError('Missing batch')
    # Tensor files contain all 81 real projection pairs per arm, not layer summaries.
    import torch
    for row in result['rows']:
        batch = row['batch']
        outputs = torch.load(run/f'b{batch}-outputs.pt', map_location='cpu', weights_only=True)
        if set(outputs) != {'A', 'F'} or any(len(pairs) != 81 for pairs in outputs.values()):
            raise ValueError('Incomplete projection tensors')
        numerical = []
        for index, (a_pair, f_pair) in enumerate(zip(outputs['A'], outputs['F'])):
            numerical.append(dict(layer=index % 27, step=index // 27,
                                  exact=all(torch.equal(a, f) for a, f in zip(a_pair, f_pair)),
                                  max_abs=max(float((a-f).abs().max()) for a, f in zip(a_pair, f_pair))))
        if numerical != row['numerical'] or row['exact'] != all(item['exact'] for item in numerical):
            raise ValueError('Projection numerical summary mismatch')
        medians = {}
        for name in ('A', 'F'):
            samples = row['samples_us'][name]
            if len(samples) != 20 or any(not math.isfinite(v) or v <= 0 for v in samples):
                raise ValueError('Invalid local samples')
            medians[name] = statistics.median(samples)
            graph = row['graph'][name]
            if graph['total'] != len(graph['node_types']) or graph['kernels'] != graph['node_types'].count(0):
                raise ValueError('Graph kernel count mismatch')
        graph_pass = (row['graph']['A']['kernels'] == 162 and row['graph']['F']['kernels'] == 81
                      and all(node['memcpy'] == 0 and node['child_graphs'] == 0 for node in row['graph'].values())
                      and all(item['qkv_views_share_storage'] and item['mlp_contiguous']
                              for arm in row['layouts'].values() for item in arm))
        if graph_pass != row['graph_pass'] or row['median_us'] != medians:
            raise ValueError('Local summary mismatch')
        if row['reduction_pct'] != 100*(1-medians['F']/medians['A']):
            raise ValueError('Local reduction mismatch')
        if hashlib.sha256((run/f'b{batch}-F.hsaco').read_bytes()).hexdigest() != row['resources']['hsaco_sha256']:
            raise ValueError('F compiled binary mismatch')
    if result['status'] != local_decision(result['rows']):
        raise ValueError('Local decision mismatch')
    report = read(run/'report.json')
    if result['status'] != 'LOCAL_PASS':
        if report['decision'] != result['status'] or report['stage'] != 'local':
            raise ValueError('Expected stop at local gate')
        print('OFFLINE_CHECK_PASS', report['decision'], 'full Token/generation NOT_RUN')
        return
    cases = read(run/'cases.json')['loads']
    for stage in ('tokens-A', 'tokens-F'):
        stage_check(run/stage, 'tokens', 'candidate', cases)
    a, f = (read(run/stage/'graph-nodes.json') for stage in ('tokens-A', 'tokens-F'))
    if len(a) != len(f) or not a or any(x['kernels']-y['kernels'] != 27 or y['memcpy'] > x['memcpy']
                                       for x, y in zip(a, f)):
        raise ValueError('Full-step Graph reduction mismatch')
    raws = {}
    for stages, label in [(POLICY['screen'], 'screen'), (POLICY['confirmation'], 'confirmation')]:
        for stage in stages:
            raws[stage] = stage_check(run/stage, 'bench', 'candidate', cases)
        summary = summarize(raws, stages)
        saved = read(run/(label+'.json'))
        if any(saved[key] != value for key, value in summary.items()):
            raise ValueError('Generation timing summary mismatch')
        expected = (('PERFORMANCE_CANDIDATE' if label == 'confirmation' else 'POSITIVE_SCREEN')
                    if summary['positive'] else 'NO_GAIN')
        if saved['decision'] != expected:
            raise ValueError('Generation decision mismatch')
        if not summary['positive']:
            break
    if saved != report:
        raise ValueError('Final report mismatch')
    print('OFFLINE_CHECK_PASS', report['decision'], 'public full Token exact; diagnostic timings')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
