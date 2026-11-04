"""Causal offline replay of request-local RACER-inspired candidates.

Rankings are already restricted to the contest vocabulary. No model inference or
tree attention is performed here; this is an optimistic trajectory screen.
"""
from collections import deque
from time import perf_counter

from multi_token_verification.lookup import propose


def build_tree(root, adjacency, budget, breadth):
    # root consumes one slot; breadth allocation follows RACER equation (3).
    nodes = [(root, -1, breadth)]
    queue = deque([0])
    missing = 0
    while queue and len(nodes) < budget:
        parent = queue.popleft()
        token, _, width = nodes[parent]
        ranking = adjacency.get(token)
        if ranking is None:
            missing += 1
            continue
        for j, child in enumerate(ranking[:width]):
            if len(nodes) >= budget:
                break
            child_width = max(1, width // (2 ** (j + (parent != 0))))
            nodes.append((child, parent, child_width))
            queue.append(len(nodes) - 1)
    return nodes, missing


def match_tree(nodes, future):
    node = 0
    matched = 0
    for token in future:
        child = next((i for i, (value, parent, _) in enumerate(nodes)
                      if parent == node and value == token), None)
        if child is None:
            break
        node = child
        matched += 1
    return matched


def replay(prompt, prompt_rankings, generated, generated_rankings, mode, budget=16, breadth=4):
    """Each ranking at index i predicts the token *after* token i.

    Only committed positions populate adjacency. The pending root's ranking is
    inserted after building and matching, never before its own draft is built.
    """
    if len(prompt) != len(prompt_rankings) or len(generated) != len(generated_rankings):
        raise ValueError('Each observed token must have an aligned ranking')
    adjacency = {}
    for token, rank in zip(prompt, prompt_rankings):
        adjacency[token] = rank
    position = 0
    rounds = []
    while position < len(generated):
        root = generated[position]
        remaining = len(generated) - position - 1
        started = perf_counter()
        missing = 0
        if mode == 'copy':
            nodes, missing = build_tree(root, adjacency, budget, breadth)
        elif mode == 'last':
            rank = prompt_rankings[-1] if position == 0 else generated_rankings[position - 1]
            nodes = [(root, -1, breadth)] + [(token, 0, 1) for token in rank[:breadth]]
        elif mode == 'lookup':
            history = prompt + generated[:position + 1]
            candidates = propose(history, min(budget - 1, remaining))
            nodes = [(root, -1, 1)] + [(token, i, 1) for i, token in enumerate(candidates)]
        elif mode == 'single':
            nodes = [(root, -1, 1)]
        else:
            raise ValueError('Unknown mode')
        build_s = perf_counter() - started
        # The future is deliberately first read only after construction.
        matched = match_tree(nodes, generated[position + 1:])
        advanced = 1 + matched
        rounds.append(dict(position=position, nodes=len(nodes), missing=missing,
                           accepted=matched, advanced=advanced, build_s=build_s))
        for i in range(position, position + advanced):
            adjacency[generated[i]] = generated_rankings[i]
        position += advanced
    return rounds
