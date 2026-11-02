#!/usr/bin/env python3
"""Per-load contest-aware presentation of frozen ABCCBA evidence; no inference."""
import argparse
from pathlib import Path

from mlp_integration_abccba import review


def render(report):
    lines=[
        '# ABCCBA per-load review', '',
        'A = original baseline; B = current optimized integration; C = frozen MLP combination.', '',
        '| Load | A mean (s) | B mean (s) | C mean (s) | C/B time reduction | C/B per-load score increase* |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in report['loads']:
        a,b,c=(row['means_s'][s] for s in 'ABC')
        lines.append(f"| {row['load']} | {a:.6f} | {b:.6f} | {c:.6f} | {100*(1-c/b):.4f}% | {100*(b/c-1):.4f}% |")
    lines += [
        '', '*For the same per-load field-best reference time, score_C / score_B = time_B / time_C.',
        'These are diagnostic repeated-run means, not official evaluator timings or awarded scores.', '',
        'Official performance score: sum over four loads of 10 * field_best_time_i / team_time_i,',
        'subject to per-load completion, valid output and >=80% consistency eligibility.',
        'Each field-best time must come from eligible teams on the same hardware/card count.',
        'Neither original baseline time nor the minimum of these ABCCBA samples is a substitute.',
        'Field-best times are not provided; actual points and total point increase cannot be calculated.',
        'Do not use the ratio of summed load times as a contest score or headline ranking.', '',
        'For future tradeoffs, inspect every load and use official per-load references when available.',
        ('Every load improves; C beats B for any common positive reference times.'
         if all(r['means_s']['C']<r['means_s']['B'] for r in report['loads'])
         else 'Some loads do not improve; actual field-best references are needed to assess the score tradeoff.'), '',
        f"Frozen acceptance decision: {report['decision']}; full-token gate: {report['full_tokens']}.",
        'The original frozen policy/raw report is preserved. No collection, timing, consistency or',
        'dispatch changes are made by this presentation tool. Candidate acceptance is not a merge approval.',
    ]
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='Exact completed session directory')
    args=p.parse_args()
    print(render(review(args.out.resolve())),end='')
