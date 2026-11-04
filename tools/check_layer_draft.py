#!/usr/bin/env python3
"""Exercise Draft rollback and catch-up independently of any DCU model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.layer_draft import LayerDraft


class FakeDraft(LayerDraft):
    def __init__(self):
        self.cache = None
        self.cached_tokens = 0
        self.snapshots = []

    def advance(self, tokens, cache):
        context = list(cache or ()) + list(tokens)
        return sum((i + 1) * token for i, token in enumerate(context)) % 19, tuple(context)


def main():
    draft = FakeDraft()
    history = [3, 5, 7, 2]
    for limit, accepted in [(4, 0), (4, 2), (0, 0), (4, 4), (1, 1), (4, 1), (0, 0), (4, 3)]:
        proposals = draft.propose(history, limit)
        expected = []
        context = list(history)
        for _ in range(limit):
            token = sum((i + 1) * x for i, x in enumerate(context)) % 19
            expected.append(token)
            context.append(token)
        assert proposals == expected
        draft.commit(accepted)
        history.extend(proposals[:accepted] + [11])
        assert tuple(history[:draft.cached_tokens]) == (draft.cache or ())
    print('PASS Draft KV rollback, full acceptance and catch-up; CPU simulation only')


if __name__ == '__main__':
    main()
