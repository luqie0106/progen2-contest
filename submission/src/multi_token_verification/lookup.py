"""Request-local, deterministic proposals and exact greedy prefix acceptance."""


def propose(history, limit, min_ngram=2, max_ngram=8):
    """Prefer longest n-gram, longest available proposal, then recency.

    Every proposed token is already present in this request's history. Overlap
    with the suffix is legal, but extrapolation beyond observed history is not.
    """
    if limit <= 0:
        return []
    for width in range(min(max_ngram, len(history) - 1), min_ngram - 1, -1):
        suffix = history[-width:]
        best = []
        for start in range(len(history) - width - 1, -1, -1):
            end = start + width
            if history[start:end] == suffix:
                candidate = history[end:min(end + limit, len(history))]
                if len(candidate) > len(best):
                    best = candidate
                if len(best) == limit:
                    return best
        if best:
            return best
    return []


def propose_cyclic(history, limit, min_ngram=2, max_ngram=8):
    """``propose``, continued periodically when the copied span reaches the history end.

    If the match ends at the last token, the history ends in a repeat of period
    ``len(candidate)``; continuing that period only reuses this request's tokens.
    Every candidate is still verified by the full FP32 model before commit.
    """
    candidate = propose(history, limit, min_ngram, max_ngram)
    if not candidate or len(candidate) >= limit or history[-len(candidate):] != candidate:
        return candidate
    return [candidate[i % len(candidate)] for i in range(limit)]


def accept(candidates, predictions):
    """logits([pending,c1,...,cK])[i] predicts candidate i, or the bonus.

    The final emitted token is pending, with no committed KV of its own yet.
    The verifier commits pending + the accepted candidates, discarding the
    speculative suffix by moving the logical length only.
    """
    if len(predictions) != len(candidates) + 1:
        raise ValueError('Expected one prediction per verification input')
    matched = 0
    for candidate, prediction in zip(candidates, predictions):
        if candidate != prediction:
            break
        matched += 1
    return predictions[:matched + 1], matched


def plan_rows(histories, prefix_length, count, k, proposer=propose):
    """Prepare per-row logical positions and padded, request-local proposals."""
    active = [len(history) - prefix_length < count for history in histories]
    candidates = [proposer(history, min(k, count - (len(history) - prefix_length) - 1))
                  if live else [] for history, live in zip(histories, active)]
    sizes = [len(row) + 1 for row in candidates]
    width = max(sizes)
    inputs = [[history[-1]] + row + [0] * (width - size)
              for history, row, size in zip(histories, candidates, sizes)]
    return dict(active=active, candidates=candidates, sizes=sizes, inputs=inputs,
                positions=[len(history) - 1 for history in histories])


def commit_rows(histories, plan, predictions, prefix_length):
    """Commit each row independently. Padded logits and finished rows are ignored."""
    rows = []
    for history, candidates, size, actual, active in zip(
            histories, plan['candidates'], plan['sizes'], predictions, plan['active']):
        emitted, matched = accept(candidates, actual[:size]) if active else ([], 0)
        history.extend(emitted)
        rows.append(dict(active=active, candidates=len(candidates), accepted=matched,
                         advanced=len(emitted), generated=len(history) - prefix_length,
                         logical_kv_length=len(history) - 1))
    return rows


def compact_indices(histories, slots, prefix_length, count):
    """Pack active rows only when a smaller power-of-two bucket is available."""
    live = [index for index, slot in enumerate(slots) if len(histories[slot]) - prefix_length < count]
    if not live:
        return None
    bucket = 1 << (len(live) - 1).bit_length()
    if bucket == len(slots):
        return None
    padding = [index for index, slot in enumerate(slots) if len(histories[slot]) - prefix_length == count]
    return live + padding[:bucket - len(live)]
