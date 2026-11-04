#!/usr/bin/env python3
"""CPU-only divergent-row Draft alignment and padding/rollback regression."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.history import HistoryCandidates, history_plan
from multi_token_verification.lookup import commit_rows
from multi_token_verification.adaptive import graph_width
from tools.multi_token_draft import summarize
from multi_token_verification.adaptive import WideAdaptiveK, WideBackoffK


def main():
    checks = 0
    divergent = False
    for batch in (1, 4, 8):
        for count in (2, 17, 64, 256):
            length = 32
            def predict(context, index):
                return (sum(context[-3:]) + index) % 7
            prompts = [[(j + row) % 7 for j in range(length)] for row in range(batch)]
            references = []
            for index, prompt in enumerate(prompts):
                history = list(prompt)
                for _ in range(count):
                    history.append(predict(history, index))
                references.append(history)
            histories = [row + [predict(row, index)] for index, row in enumerate(prompts)]
            caches = [HistoryCandidates(range(7)) for _ in prompts]
            kv = [row + [None] * (count + 64) for row in prompts]
            iterations = []
            while any(len(row) - length < count for row in histories):
                plan = history_plan(histories, caches, length, count, [64] * batch)
                width = graph_width(len(plan['inputs'][0]))
                predictions = []
                for index, (inputs, position) in enumerate(zip(plan['inputs'], plan['positions'])):
                    kv[index][position:position + width] = inputs + [0] * (width - len(inputs))
                    predictions.append([predict(kv[index][:position + j + 1], index) for j in range(width)])
                rows = commit_rows(histories, plan, predictions, length)
                divergent |= len({row['generated'] for row in rows}) > 1
                for index, history in enumerate(histories):
                    assert kv[index][:len(history) - 1] == history[:-1]
                    assert history == references[index][:len(history)]
                iterations.append(dict(rows=rows, width=width, draft_s=.001, verification_s=.01, commit_s=.001))
            assert histories == references
            assert summarize(iterations, batch, count)['slowest_row_advanced'] == count - 1
            checks += 1
    assert divergent
    policy = WideAdaptiveK(2)
    assert policy.limits() == [4, 4]
    for expected in (8, 16, 32, 64, 64):
        policy.observe([dict(active=True, candidates=policy.caps[0], accepted=policy.caps[0]),
                        dict(active=True, candidates=0, accepted=0)])
        assert policy.limits()[0] == expected
    policy.observe([dict(active=True, candidates=64, accepted=0),
                    dict(active=True, candidates=4, accepted=4)])
    assert policy.limits() == [0, 8]
    policy = WideBackoffK(2)
    fail = dict(active=True, candidates=4, accepted=0)
    idle = dict(active=True, candidates=0, accepted=0)
    for cooldown in (4, 8, 16, 32, 32):
        policy.observe([fail, idle])
        assert policy.cooldown == [cooldown, 0]
        for _ in range(cooldown):
            policy.observe([idle, idle])
        assert policy.limits() == [4, 4]
    policy.observe([dict(active=True, candidates=4, accepted=1), idle])
    policy.observe([fail, idle])
    assert policy.cooldown == [4, 0]
    print('PASS %d legal-history scenarios including divergent B8 progress and rejected KV overwrite; CPU simulation only' % checks)


if __name__ == '__main__':
    main()
