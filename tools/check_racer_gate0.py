#!/usr/bin/env python3
"""Exercise candidate ancestry, causal state, ties and request isolation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.racer_gate0 import rankings
from tools.racer_gate0_logic import build_tree, match_tree, replay


def main():
    assert rankings([[1.0, 1.0, 0.0]], [7, 2, 4]) == [[7, 2, 4]]
    nodes, missing = build_tree(1, {1: [2, 3], 2: [4, 5], 3: [6, 7]}, 7, 2)
    assert nodes == [(1, -1, 2), (2, 0, 2), (3, 0, 1), (4, 1, 1), (5, 1, 1), (6, 2, 1)]
    assert missing == 3
    assert match_tree(nodes, [2, 5, 7]) == 2
    assert match_tree(nodes, [3, 5]) == 1
    assert build_tree(9, {}, 8, 4)[1] == 1
    prompt = [1, 2, 1]
    prompt_ranks = [[2, 1], [1, 2], [2, 1]]
    generated = [1, 2, 1, 2]
    ranks = [[2, 1], [1, 2], [2, 1], [1, 2]]
    for mode in ('single', 'lookup', 'last', 'copy'):
        rows = replay(prompt, prompt_ranks, generated, ranks, mode, 8, 2)
        assert sum(r['advanced'] for r in rows) == len(generated)
        assert all(r['accepted'] + 1 == r['advanced'] for r in rows)
    # A root never uses its own future ranking when constructing its draft.
    before = replay([3], [[1, 2]], [1, 2], [[2, 1], [1, 2]], 'copy', 8, 2)
    after = replay([3], [[1, 2]], [1, 2], [[1, 2], [2, 1]], 'copy', 8, 2)
    assert before[0]['nodes'] == after[0]['nodes'] == 1
    assert before[0]['accepted'] == after[0]['accepted'] == 0
    # Repeating a request cannot inherit another request's adjacency.
    again = replay([3], [[1, 2]], [1, 2], [[2, 1], [1, 2]], 'copy', 8, 2)
    assert [r['nodes'] for r in again] == [r['nodes'] for r in before]
    # A pending token equal to a prior token must use its most recent ranking.
    recent = replay([1, 1], [[2, 1], [1, 2]], [1, 1], [[2, 1], [1, 2]], 'copy', 2, 1)
    assert recent[0]['accepted'] == 1
    print('RACER_GATE0_LOGIC=PASS')


if __name__ == '__main__':
    main()
