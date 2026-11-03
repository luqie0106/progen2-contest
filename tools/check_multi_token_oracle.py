#!/usr/bin/env python3
"""CPU-only Oracle alignment and diagnostic evidence gate regressions."""
import copy
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.lookup import commit_rows
from multi_token_verification.adaptive import graph_width
from tools.multi_token_oracle import oracle_plan, summarize_oracle, compare_oracle, check_oracle


def simulate(batch, count, k, length=32):
    def next_token(context, row):
        return (sum(context[-3:]) + row) % 7

    prompts = [[(row + j) % 7 for j in range(length)] for row in range(batch)]
    references = []
    for row, prompt in enumerate(prompts):
        history = list(prompt)
        for _ in range(count):
            history.append(next_token(history, row))
        references.append(history[length:])
    histories = [prompt + reference[:1] for prompt, reference in zip(prompts, references)]
    caches = [prompt + [None] * (count + 64) for prompt in prompts]
    iterations = []
    while len(histories[0]) - length < count:
        plan = oracle_plan(histories, references, length, count, k)
        width = graph_width(len(plan['inputs'][0]))
        predictions = []
        for row, (inputs, position) in enumerate(zip(plan['inputs'], plan['positions'])):
            padded = inputs + [0] * (width - len(inputs))
            caches[row][position:position + width] = padded
            predictions.append([next_token(caches[row][:position + offset + 1], row) for offset in range(width)])
        rows = commit_rows(histories, plan, predictions, length)
        for row, history in enumerate(histories):
            assert caches[row][:len(history) - 1] == history[:-1]
        iterations.append(dict(rows=rows, execution_width=width, verification_wall_s=.01,
                               oracle_lookup_wall_s=.001, management_wall_s=.001,
                               download_sync_wall_s=.009, iteration_wall_s=.012))
    assert [row[length:] for row in histories] == references
    return dict(iterations=iterations, phases={}, prefill_first_exact=True, kv_fp32=True,
                generated=[count] * batch, logical_kv_lengths=[length + count - 1] * batch), references


def fixture():
    result = dict(status='completed', decision='INCONCLUSIVE', diagnostic_only=True,
                  production_eligible=False, precision=dict(parameters_fp32=True, tf32=False, matmul='highest'),
                  oracle_loads=[], oracle_totals=[])
    for batch, length, count in ((1, 32, 256), (8, 32, 256), (4, 32, 512), (4, 512, 64)):
        load = dict(id=str((batch, length, count)), batch=batch, length=length, count=count,
                    warmups=[], screen=[], alternating=[], comparisons=[])
        for k, elapsed in ((4, 1.2), (8, .8), (16, .5)):
            metrics, references = simulate(batch, count, k, length)
            outputs = [''.join('ACDEFGH'[token] for token in row) for row in references]
            sample = dict(variant='oracle', k=k, time_s=elapsed, exact=True, diagnostic_only=True,
                          outputs=outputs, metrics=metrics, summary=summarize_oracle(metrics, count, k))
            load['screen'].append(sample)
            load['warmups'].append(dict(k=k, exact=True, perfect=True))
            load['comparisons'].append(compare_oracle(k, 2, elapsed, sample['summary']['verification_calls']))
        load['reference_outputs'] = outputs
        load['baseline'] = dict(variant='integration', time_s=2, exact=True, outputs=outputs)
        best = load['screen'][-1]
        load['alternating'] = [copy.deepcopy(load['baseline']), copy.deepcopy(best),
                               copy.deepcopy(best), copy.deepcopy(load['baseline'])]
        load['repeat_comparison'] = dict(compare_oracle(16, 2, .5, best['summary']['verification_calls']),
                                         both_pairs_positive=True)
        result['oracle_loads'].append(load)
    result['oracle_totals'] = [dict(k=k, integration_s=8, oracle_s=4 * value,
                                  reduction_percent=100 * (1 - value / 2), diagnostic_only=True)
                               for k, value in ((4, 1.2), (8, .8), (16, .5))]
    return result


def main():
    checks = 0
    for batch, count, k in itertools.product((1, 4, 8), (2, 3, 5, 6, 17, 33, 64, 256, 512), (4, 8, 16, 32, 64)):
        metrics, _ = simulate(batch, count, k)
        summary = summarize_oracle(metrics, count, k)
        assert summary['perfect'] and summary['verification_calls'] == summary['ideal_verification_calls']
        checks += 1
    histories = [[9, 8, 7]]
    plan = oracle_plan(histories, [[7, 2, 3, 4, 5, 6]], 2, 6, 4)
    assert plan['inputs'] == [[7, 2, 3, 4, 5]] and plan['positions'] == [2]
    rows = commit_rows(histories, plan, [[2, 99, 88, 77, 66]], 2)
    assert histories == [[9, 8, 7, 2, 99]] and rows[0]['accepted'] == 1
    assert compare_oracle(16, 1, 1.2, 15)['extra_draft_budget_to_break_even_s'] < 0
    assert compare_oracle(16, 1, .5, 15)['extra_draft_budget_for_60_percent_s'] < 0
    result = fixture()
    assert check_oracle(result)['offline_check'] == 'PASS'
    wide = copy.deepcopy(result)
    wide.update(oracle_ks=[16, 32, 64], oracle_wide=True)
    for load in wide['oracle_loads']:
        load['screen'], load['warmups'], load['comparisons'], load['alternating'] = [], [], [], []
        load.pop('repeat_comparison')
        for k in wide['oracle_ks']:
            metrics, references = simulate(load['batch'], load['count'], k, load['length'])
            outputs = [''.join('ACDEFGH'[token] for token in row) for row in references]
            sample = dict(variant='oracle', k=k, time_s=.5, exact=True, diagnostic_only=True,
                          outputs=outputs, metrics=metrics, summary=summarize_oracle(metrics, load['count'], k))
            load['screen'].append(sample)
            load['warmups'].append(dict(k=k, exact=True, perfect=True))
            load['comparisons'].append(compare_oracle(k, 2, .5, sample['summary']['verification_calls']))
    wide['oracle_totals'] = [dict(k=k, integration_s=8, oracle_s=2,
                                 reduction_percent=75, diagnostic_only=True) for k in wide['oracle_ks']]
    assert check_oracle(wide)['offline_check'] == 'PASS'
    mutations = [
        lambda r: r.__setitem__('production_eligible', True),
        lambda r: r.__setitem__('decision', 'PERFORMANCE_CANDIDATE'),
        lambda r: r['oracle_totals'][0].__setitem__('oracle_s', 0),
        lambda r: r['oracle_loads'][0]['screen'][0]['summary'].__setitem__('target_calls', 1),
        lambda r: r['oracle_loads'][0]['screen'][0]['metrics']['iterations'][0]['rows'][0].__setitem__('accepted', 0),
        lambda r: r['oracle_loads'][0]['screen'][0]['metrics']['iterations'][0].__setitem__('execution_width', 17),
        lambda r: r['oracle_loads'][0]['screen'][0]['metrics']['logical_kv_lengths'].__setitem__(0, 288),
        lambda r: r['oracle_loads'][0]['comparisons'][0].__setitem__('extra_draft_budget_for_60_percent_s', 2),
        lambda r: r['oracle_loads'][0]['alternating'].clear(),
    ]
    for mutate in mutations:
        broken = copy.deepcopy(result)
        mutate(broken)
        try:
            check_oracle(broken)
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid Oracle evidence was accepted')
    root = Path(__file__).resolve().parents[1]
    assert all('multi_token_oracle' not in path.read_text() for path in (root / 'multi_token_verification').glob('*.py'))
    print('PASS %d Oracle alignment/tail scenarios, target mismatch commit, diagnostic isolation, '
          'and %d evidence rejection regressions. No model or DCU validation.' % (checks, len(mutations)))


if __name__ == '__main__':
    main()
