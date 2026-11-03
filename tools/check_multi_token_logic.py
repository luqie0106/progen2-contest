#!/usr/bin/env python3
"""Dependency-free regression checks for proposals, alignment and KV commit."""
import itertools
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.lookup import accept, propose, plan_rows, commit_rows, compact_indices
from multi_token_verification.adaptive import AdaptiveK, limit_plan, graph_width
from multi_token_verification.history import HistoryCandidates, history_plan
from tools.multi_token_full import check_metrics
from tools.multi_token_recovery import check_compact_preparation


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
    buckets_seen = set()
    for batch, k, count, adaptive_enabled, graph_padding, history_enabled in itertools.product(
            (4, 8), (4, 8, 16), (2, 17, 64), (False, True), (False, True), (False, True)):
        prompts = [[(row + i * i) % 7 for i in range(12)] for row in range(batch)]
        histories = [prompt + [next_token(prompt, row)] for row, prompt in enumerate(prompts)]
        expected = []
        for row, prompt in enumerate(prompts):
            sequence = list(prompt)
            for _ in range(count):
                sequence.append(next_token(sequence, row))
            expected.append(sequence)
        caches = [prompt + [None] * (count + 16) for prompt in prompts]
        slots = list(range(batch))
        policy = AdaptiveK(batch) if adaptive_enabled else None
        request_caches = [HistoryCandidates(range(7)) for _ in range(batch)] if history_enabled else None
        iterations = []
        while any(len(row) - 12 < count for row in histories):
            packed = compact_indices(histories, slots, 12, count)
            if packed is not None:
                assert len(packed) < len(slots) and len(packed) in (1, 2, 4)
                selected = [list(caches[index]) for index in packed]
                caches[:len(packed)] = selected
                slots = [slots[index] for index in packed]
            buckets_seen.add(len(slots))
            current = [histories[slot] for slot in slots]
            limits = policy.limits() if policy is not None else [k] * batch
            if request_caches is not None:
                plan = history_plan(current, [request_caches[slot] for slot in slots], 12, count,
                                    [min(k, limits[slot]) for slot in slots])
            else:
                plan = plan_rows(current, 12, count, k)
                if policy is not None:
                    plan = limit_plan(current, plan, [limits[slot] for slot in slots])
            predictions = []
            execution_width = len(plan['inputs'][0])
            if graph_padding:
                execution_width = graph_width(execution_width)
            for index, (inputs, position) in enumerate(zip(plan['inputs'], plan['positions'])):
                inputs = inputs + [0] * (execution_width - len(inputs))
                assert position + len(inputs) <= len(caches[index])
                caches[index][position:position + len(inputs)] = inputs
                predictions.append([next_token(caches[index][:position + j + 1], slots[index])
                                    for j in range(len(inputs))])
            committed = commit_rows(current, plan, predictions, 12)
            rows = [dict(active=False, candidates=0, accepted=0, advanced=0,
                         generated=len(history) - 12, logical_kv_length=len(history) - 1)
                    for history in histories]
            for index, (slot, state) in enumerate(zip(slots, committed)):
                rows[slot] = state
                assert caches[index][:state['logical_kv_length']] == histories[slot][:-1]
                checks += 1
            if policy is not None:
                policy.observe(rows)
            iterations.append(dict(rows=rows))
        assert histories == expected
        check_metrics(dict(kv_fp32=True, generated=[count] * batch,
                           logical_kv_lengths=[12 + count - 1] * batch, iterations=iterations),
                      batch, 12, count, k)
    assert buckets_seen == {1, 2, 4, 8}
    observed = [99, 1, 2, 1, 2, 1]
    cache = HistoryCandidates({1, 2})
    assert cache.propose(observed, 16) == [2, 1] * 8
    snapshot = copy.deepcopy(cache.transitions)
    assert cache.propose(observed, 16) == [2, 1] * 8
    assert cache.observed == observed and cache.transitions == snapshot
    assert observed == [99, 1, 2, 1, 2, 1]
    assert HistoryCandidates({1, 2}).propose([99], 16) == []
    assert HistoryCandidates({1, 2, 3}).propose([1, 2, 1, 3], 1) == [1]
    assert HistoryCandidates({1, 2}).propose([1, 2], 1) == [2]
    cache.propose(observed + [2], 0)
    assert cache.observed == observed + [2]
    assert len(cache.observed) == 7
    assert [graph_width(width) for width in range(1, 18)] == [1] + [5] * 4 + [9] * 4 + [17] * 8
    assert [graph_width(width) for width in (18, 33, 34, 65)] == [33, 33, 65, 65]
    for width in (0, 66):
        try:
            graph_width(width)
        except ValueError:
            pass
        else:
            raise AssertionError('Unsupported verification width accepted')
    policy = AdaptiveK(1)
    assert policy.limits() == [16]
    policy.observe([dict(active=True, candidates=16, accepted=0)])
    for remaining in (4, 3, 2, 1):
        assert policy.limits() == [0] and policy.cooldown == [remaining]
        policy.observe([dict(active=True, candidates=0, accepted=0)])
    assert policy.limits() == [4]
    policy.observe([dict(active=True, candidates=4, accepted=4)])
    assert policy.limits() == [8]
    policy.observe([dict(active=True, candidates=8, accepted=8)])
    assert policy.limits() == [16]
    for batch in (4, 8):
        shapes = [dict(batch=bucket, width=width, gelu_elements=bucket * width * 4 * 1536)
                  for bucket in (1, 2, 4, 8) if bucket <= batch for width in range(1, 18)]
        check_compact_preparation(batch, shapes, 1536)
        incomplete = [shape for shape in shapes if (shape['batch'], shape['width']) != (2, 9)]
        try:
            check_compact_preparation(batch, incomplete, 1536)
        except AssertionError:
            pass
        else:
            raise AssertionError('Missing small-bucket prewarm shape was accepted')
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
