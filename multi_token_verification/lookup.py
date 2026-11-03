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
