#!/usr/bin/env python3
"""CPU-only compute evidence gate regression; no performance claim."""
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_multi_token_oracle import simulate
from tools.multi_token_oracle import summarize_oracle
from tools.multi_token_compute import check_compute


def main():
    result = dict(status='completed', decision='INCONCLUSIVE', diagnostic_only=True,
                  production_eligible=False, precision=dict(parameters_fp32=True, tf32=False), compute_loads=[])
    for batch, count in ((8, 256), (4, 512)):
        metrics, references = simulate(batch, count, 64)
        outputs = [''.join('ACDEFGH'[token] for token in row) for row in references]
        samples = [dict(variant=variant, time_s=elapsed, outputs=outputs, exact=True,
                        metrics=metrics, summary=summarize_oracle(metrics, count, 64))
                   for variant, elapsed in (('aten', 2), ('compiled-joined', 1))]
        result['compute_loads'].append(dict(id=str(batch), batch=batch, length=32, count=count,
                                           reference_outputs=outputs, samples=samples, reduction_percent=50))
    assert check_compute(result)['offline_check'] == 'PASS'
    bad = copy.deepcopy(result)
    bad['compute_loads'][0]['samples'][1]['metrics']['kv_fp32'] = False
    try:
        check_compute(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError('Accepted invalid KV precision')
    print('PASS same-K64 compute evidence gate and invalid precision rejection; CPU simulation only')


if __name__ == '__main__':
    main()
