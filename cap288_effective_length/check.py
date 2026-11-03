"""Recompute saved numerical and timing gates, without inference or profiling."""
import argparse
import hashlib
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from cap288_effective_length.probe import BATCHES, LENGTHS, decide
from cap288_effective_length.run import POLICY, read, summarize
from long_kv_attention.run_screen import stage_check


def check(run):
    if (run/'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Experiment failed; inspect failure.txt and the printed stage log')
    if read(run/'policy.json') != POLICY:
        raise ValueError('Frozen policy differs')
    for name, digest in read(run/'compiled-artifacts.json').items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Compiled artifact mismatch: '+name)
    local = read(run/'local.json')
    import torch
    for batch in BATCHES:
        tensors = torch.load(run/f'b{batch}-samples.pt', map_location='cpu', weights_only=True)
        if sorted(tensors) != list(LENGTHS):
            raise ValueError('Incomplete actual inputs')
        compiler = read(run/f'b{batch}-compiler.json')
        if hashlib.sha256((run/f'b{batch}-tile128.hsaco').read_bytes()).hexdigest() != compiler['hsaco_sha256']:
            raise ValueError('Tile128 binary mismatch')
        addresses = []
        for length in LENGTHS:
            row = next(r for r in local['rows'] if r['batch'] == batch and r['length'] == length)
            sample = tensors[length]
            a, b = sample['A'], sample['B']
            passed = (a.dtype == b.dtype == torch.float32 and tuple(a.shape) == (batch,16,1,96)
                      and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                      and bool(torch.allclose(a, b, rtol=POLICY['numerical_rtol'], atol=POLICY['numerical_atol'])))
            if passed != row['numerical']['passed']:
                raise ValueError('Raw attention outputs disagree with numerical decision')
            if not torch.equal(b, sample['B_after_replays']) or not row['stable']:
                raise ValueError('Captured output changed on replay')
            if tuple(sample['k'].shape) != (batch,16,288,96) or sample['v'].shape != sample['k'].shape:
                raise ValueError('KV capacity or shape changed')
            if int(sample['visible'].sum()) != length or not bool(sample['visible'][:length].all()):
                raise ValueError('Invalid real input mask')
            addresses.append(row['buffer_addresses'])
            medians = {}
            for name in ('A', 'B'):
                samples = row['samples_us'][name]
                if len(samples) != 20 or any(not math.isfinite(x) or x <= 0 for x in samples):
                    raise ValueError('Invalid raw event samples')
                medians[name] = statistics.median(samples)
            if row['median_us'] != medians or row['reduction_pct'] != 100*(1-medians['B']/medians['A']):
                raise ValueError('Local timing summary mismatch')
        if any(a != addresses[0] for a in addresses) or not torch.equal(tensors[33]['B'], tensors[33]['B_rewind']):
            raise ValueError('Addresses or output changed after switching lengths')
    decision = decide(local['rows'])
    if any(local[k] != value for k, value in decision.items()):
        raise ValueError('Local dispatch decision mismatch')
    report = read(run/'report.json')
    if local['status'] != 'LOCAL_PASS':
        if report['decision'] != local['status'] or report['stage'] != 'local':
            raise ValueError('Unexpected local-stop report')
        print('OFFLINE_CHECK_PASS', report['decision'], 'candidate full Token/generation NOT_RUN')
        return
    batches = read(run/'dispatch.json')['batches']
    if batches != local['eligible_batches']:
        raise ValueError('Full-model dispatch differs from frozen local gate')
    cases = read(run/'cases.json')['loads']
    for stage in ('tokens-A', 'tokens-B'):
        stage_check(run/stage, 'tokens', 'candidate', cases)
    a, b = (read(run/stage/'lifecycle.json') for stage in ('tokens-A', 'tokens-B'))
    if any(x['outputs'] != y['outputs'] for x,y in zip(a,b)):
        raise ValueError('Lifecycle output mismatch')
    raws = {}
    for stages, label in [(POLICY['screen'], 'screen'), (POLICY['confirmation'], 'confirmation')]:
        for stage in stages:
            raws[stage] = stage_check(run/stage, 'bench', 'candidate', cases)
        summary = summarize(raws, stages, batches)
        saved = read(run/(label+'.json'))
        for key, value in summary.items():
            if isinstance(value, float):
                # Python 3.12+ sum can differ from server Python 3.10 by one ulp.
                if not math.isclose(saved[key], value, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError('Full generation summary mismatch: '+key)
            elif saved[key] != value:
                raise ValueError('Full generation summary mismatch: '+key)
        expected = (('PERFORMANCE_CANDIDATE' if label == 'confirmation' else 'POSITIVE_SCREEN')
                    if summary['positive'] else 'NO_GAIN')
        if saved['decision'] != expected:
            raise ValueError('Full generation decision mismatch')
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
