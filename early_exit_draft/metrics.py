"""Metrics only; oracle-context values are never actual draft acceptance."""
from statistics import mean, median
import math

LAYERS = (6, 9, 12, 15, 18, 21, 24, 27)


def simulate(hits, k):
    pos = accepted = rounds = 0
    while pos < len(hits):
        a = 0
        # Leave room for the correction/bonus; cap the final output.
        while a < k and pos + a < len(hits) and hits[pos + a]:
            a += 1
        advance = min(a + 1, len(hits) - pos)
        accepted += a
        pos += advance
        rounds += 1
    return dict(accepted_per_round=accepted / rounds, advance_per_round=len(hits) / rounds,
                rounds=rounds, tokens=len(hits))


def summarize(ranks):
    hits = [r == 0 for r in ranks]
    runs, run = [], 0
    for hit in hits + [False]:
        if hit:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    ordered = sorted(runs)
    return dict(positions=len(ranks), top1=mean(hits), top2=mean(r < 2 for r in ranks),
                top4=mean(r < 4 for r in ranks), mean_run=mean(runs) if runs else 0,
                median_run=median(runs) if runs else 0,
                p90_run=ordered[math.ceil(.9 * len(ordered))-1] if runs else 0,
                max_run=max(runs, default=0), zero_hit_ratio=1-mean(hits),
                run_histogram={str(n): runs.count(n) for n in sorted(set(runs))},
                simulation={str(k): simulate(hits, k) for k in (4, 8, 16)})


def aggregate(rows):
    # Equal full-length rows: rates are position-weighted. Runs never cross rows.
    result = {k: mean(r[k] for r in rows) for k in ('top1','top2','top4','zero_hit_ratio')}
    hist = {}
    for row in rows:
        for length, count in row['run_histogram'].items():
            hist[length] = hist.get(length, 0) + count
    runs = sorted(int(n) for n, count in hist.items() for _ in range(count))
    result.update(mean_run=mean(runs) if runs else 0, median_run=median(runs) if runs else 0,
                  p90_run=runs[math.ceil(.9*len(runs))-1] if runs else 0,
                  max_run=max(runs, default=0), run_histogram=hist)
    # Independent row progress, batch latency determined by the slowest row.
    result['simulation'] = {}
    for k in ('4','8','16'):
        sims = [r['simulation'][k] for r in rows]
        result['simulation'][k] = dict(
            independent_mean_advance=mean(s['advance_per_round'] for s in sims),
            batch_rounds=max(s['rounds'] for s in sims),
            batch_advance=min(s['tokens'] for s in sims)/max(s['rounds'] for s in sims))
    return result
