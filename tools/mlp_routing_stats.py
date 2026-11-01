"""Dependency-free paired block bootstrap; no outlier removal or promotion gate."""
import random
import statistics as S

from mlp_native_common import distribution, quantile


def summarize(rows, modes, bootstrap=3000, seed=20261101):
    blocks = sorted({r['block'] for r in rows})
    if blocks != list(range(len(blocks))) or len(blocks) < 2:
        raise ValueError('Incomplete blocks')
    means = {}
    for mode in modes:
        means[mode] = []
        for block in blocks:
            legs = [r for r in rows if r['block'] == block and r['mode'] == mode]
            if len(legs) != 2:
                raise ValueError('Expected two legs per mode/block')
            means[mode].append(S.mean(r['wall_us'] for r in legs))
    pairs = [('A', 'B'), ('B', 'C'), ('A', 'C')]
    pairs += [(m.split('_')[0], m) for m in modes if '_' in m]
    result = dict(distributions={m: distribution([r['wall_us'] for r in rows if r['mode'] == m])
                                 for m in modes}, comparisons={})
    for a, b in pairs:
        savings = [x-y for x, y in zip(means[a], means[b])]
        relative = [100*(1-y/x) for x, y in zip(means[a], means[b])]
        rng = random.Random(seed)
        samples = [rng.choices(range(len(blocks)), k=len(blocks)) for _ in range(bootstrap)]
        def ci(values):
            boot = [S.mean(values[i] for i in ids) for ids in samples]
            return [quantile(boot, .025), quantile(boot, .975)]
        result['comparisons'][a+'->'+b] = dict(
            saving_us_by_block=savings, relative_improvement_percent_by_block=relative,
            mean_saving_us=S.mean(savings), ci95_saving_us=ci(savings),
            mean_relative_improvement_percent=S.mean(relative), ci95_relative_percent=ci(relative),
            interpretation='Positive favors second mode; block bootstrap, not independent legs')
    return result
