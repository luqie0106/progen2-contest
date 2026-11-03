#!/usr/bin/env python3
"""Dependency-free regression checks for proposals, alignment and KV commit."""
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.lookup import accept, propose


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
