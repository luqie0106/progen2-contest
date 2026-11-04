#!/usr/bin/env python3
"""CPU simulation of independent-row previous-prediction Draft verification."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.jacobi import JacobiDraft
from multi_token_verification.adaptive import limit_plan
from multi_token_verification.lookup import commit_rows


def predict(context, row):
    return (sum((i + 1) * token for i, token in enumerate(context[-5:])) + row) % 7


def main():
    for batch in (1, 4, 8):
        for count in (2, 17, 64):
            length = 8
            prompts = [[(i + row) % 7 for i in range(length)] for row in range(batch)]
            reference = [list(p) for p in prompts]
            for row in range(batch):
                for _ in range(count):
                    reference[row].append(predict(reference[row], row))
            histories = [p + [predict(p, row)] for row, p in enumerate(prompts)]
            drafts = [JacobiDraft() for _ in range(batch)]
            while any(len(h) - length < count for h in histories):
                active = [len(h) - length < count for h in histories]
                candidates = [d.propose(h, min(4, count - (len(h) - length) - 1)) if a else []
                              for d, h, a in zip(drafts, histories, active)]
                plan = limit_plan(histories, dict(active=active, candidates=candidates,
                                  positions=[len(h) - 1 for h in histories]), [4] * batch)
                predictions = []
                for row, inputs in enumerate(plan['inputs']):
                    context = histories[row][:-1].copy()
                    outputs = []
                    for token in inputs:
                        context.append(token)
                        outputs.append(predict(context, row))
                    predictions.append(outputs)
                rows = commit_rows(histories, plan, predictions, length)
                for row, state in enumerate(rows):
                    if state['active']:
                        drafts[row].observe(predictions[row][:plan['sizes'][row]], state['accepted'])
                    assert histories[row] == reference[row][:len(histories[row])]
            assert histories == reference
    print('PASS independent-row Jacobi candidate rollback and exact greedy output; CPU simulation only')


if __name__ == '__main__':
    main()
