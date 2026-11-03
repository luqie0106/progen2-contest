"""Offline verification of this run's raw local timings and trace count."""
import json
import math
from pathlib import Path
import statistics
import sys
from probe import trace_summary


def check(run):
    if int((run/'exit-code.txt').read_text()) != 0:
        raise ValueError('Experiment process failed; inspect console.log')
    result = json.loads((run/'local.json').read_text())
    if [r['batch'] for r in result['rows']] != [1, 8]:
        raise ValueError('Expected B1 and B8')
    passes = []
    for row in result['rows']:
        medians = {}
        for name in ('A', 'F', 'P'):
            samples = row['samples_us'][name]
            if len(samples) != 20 or any(not math.isfinite(v) or v <= 0 for v in samples):
                raise ValueError('Invalid raw samples')
            medians[name] = statistics.median(samples)
            if trace_summary(run/f"b{row['batch']}-{name}.trace.json") != row['trace'][name]:
                raise ValueError('Trace summary mismatch')
        if medians != row['median_us']:
            raise ValueError('Median mismatch')
        passed = (all(v['exact'] for v in row['numerical'].values())
                  and all(v['status'] == 'observed' for v in row['trace'].values())
                  and medians['P'] < .99*min(medians['A'], medians['F']))
        if passed != row['local_pass']:
            raise ValueError('Local decision mismatch')
        passes.append(passed)
    if (result['status'] == 'LOCAL_PASS') != all(passes):
        raise ValueError('Final local decision mismatch')
    print('OFFLINE_CHECK_PASS', result['status'], 'Full Token and end-to-end NOT_RUN')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
