#!/usr/bin/env python3
"""Dependency-free regression checks for proposals, alignment and KV commit."""
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.lookup import accept, propose, plan_rows, commit_rows
from tools.multi_token_full import check_metrics


def main():
    assert propose([1] * 40, 16) == [1] * 16
    assert propose([0, 1, 2, 3, 4], 16) == []
    assert propose([1, 2, 3, 4, 1, 2], 4) == [3, 4, 1, 2]
    assert propose([1, 2, 1, 2], 0) == []
    assert propose([1, 2, 1, 2], 16) == [1, 2]
    checks = 0
    for k in (4, 8, 16):
        candidates = list(range(k))
        for matched in range(k + 1):
            predictions = candidates[:matched] + [99] * (k + 1 - matched)
            emitted, accepted = accept(candidates, predictions)
            assert accepted == matched
            assert emitted == candidates[:matched] + [99]
            # pending + accepted candidates are committed. Last emitted token
            # remains pending, so a rejected/stale KV suffix must be invisible.
            old_length = 32
            staged = ['old'] * old_length + ['pending'] + candidates
            logical_length = old_length + len(emitted)
            assert staged[:logical_length] == ['old'] * old_length + ['pending'] + candidates[:matched]
            checks += 1
    assert accept([], [7]) == ([7], 0)
    mixed_progress = False
    for batch, k, count in itertools.product((1, 4, 8), (4, 8, 16), (1, 2, 17, 33)):
        prompts = [[(row + i * i) % 7 for i in range(12)] for row in range(batch)]

        def next_token(context, row):
            return (sum(context[-3:]) + row) % (2 + row % 5)

        histories = [prompt + [next_token(prompt, row)] for row, prompt in enumerate(prompts)]
        expected = []
        for row, prompt in enumerate(prompts):
            sequence = list(prompt)
            for _ in range(count):
                sequence.append(next_token(sequence, row))
            expected.append(sequence)
        caches = [[None] * (12 + count + 16) for _ in range(batch)]
        iterations = []
        for row, prompt in enumerate(prompts):
            caches[row][:12] = prompt
        while any(len(row) - 12 < count for row in histories):
            plan = plan_rows(histories, 12, count, k)
            predictions = []
            for row, (inputs, position) in enumerate(zip(plan['inputs'], plan['positions'])):
                assert position + len(inputs) <= len(caches[row])
                caches[row][position:position + len(inputs)] = inputs
                predictions.append([next_token(caches[row][:position + j + 1], row)
                                    for j in range(len(inputs))])
            committed = commit_rows(histories, plan, predictions, 12)
            iterations.append(dict(rows=committed))
            mixed_progress |= len({row['generated'] for row in committed}) > 1
            for row, state in enumerate(committed):
                assert 1 <= state['generated'] <= count
                assert state['logical_kv_length'] == 12 + state['generated'] - 1
                assert caches[row][:state['logical_kv_length']] == histories[row][:-1]
                assert state['advanced'] == state['accepted'] + int(state['active'])
                checks += 1
        assert histories == expected
        if batch == 1:
            metrics = dict(kv_fp32=True, generated=count, logical_kv_length=12 + count - 1,
                           iterations=[item['rows'][0] for item in iterations])
        else:
            metrics = dict(kv_fp32=True, generated=[count] * batch,
                           logical_kv_lengths=[12 + count - 1] * batch, iterations=iterations)
        check_metrics(metrics, batch, 12, count, k)
    assert mixed_progress
    for size in range(1, 9):
        for history in itertools.product(range(2), repeat=size):
            history = list(history)
            for limit in (0, 1, 4, 8, 16):
                candidate = propose(history, limit)
                assert len(candidate) <= limit
                if candidate:
                    assert any(history[i:i + len(candidate)] == candidate for i in range(len(history)))
                    assert any(history[start:start + width] == history[-width:]
                               and history[start + width:start + width + len(candidate)] == candidate
                               for width in range(2, min(8, len(history) - 1) + 1)
                               for start in range(len(history) - width))
                checks += 1
    print(f'PASS {checks} proposal/alignment/commit checks. No model or DCU validation.')


if __name__ == '__main__':
    main()
