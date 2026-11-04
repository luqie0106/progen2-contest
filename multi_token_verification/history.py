"""Ephemeral n-gram transition counts from one request's observed history."""
from multi_token_verification.adaptive import limit_plan


class HistoryCandidates:
    def __init__(self, allowed_ids):
        self.allowed_ids = set(allowed_ids)
        self.max_context = 8
        self.observed = []
        self.transitions = {}

    def propose(self, history, limit):
        # Only confirmed prompt/generated tokens enter the table. Draft tokens
        # below extend a private context, without updating observed counts.
        for token in history[len(self.observed):]:
            position = len(self.observed)
            if token in self.allowed_ids:
                for width in range(min(self.max_context, position) + 1):
                    context = tuple(self.observed[-width:]) if width else ()
                    choices = self.transitions.setdefault(context, {})
                    count, _ = choices.get(token, (0, -1))
                    choices[token] = (count + 1, position)
            self.observed.append(token)
        context = list(self.observed[-self.max_context:])
        candidates = []
        for _ in range(limit):
            choices = None
            for width in range(min(self.max_context, len(context)), -1, -1):
                key = tuple(context[-width:]) if width else ()
                choices = self.transitions.get(key)
                if choices:
                    break
            if not choices:
                break
            # Frequency first, then the most recent observed transition.
            token = max(choices, key=choices.get)
            candidates.append(token)
            context.append(token)
            context = context[-self.max_context:]
        return candidates


def history_plan(histories, caches, prefix_length, count, limits):
    active = [len(history) - prefix_length < count for history in histories]
    candidates = [cache.propose(history, min(limit, count - (len(history) - prefix_length) - 1))
                  if live else []
                  for history, cache, limit, live in zip(histories, caches, limits, active)]
    plan = dict(active=active, candidates=candidates, positions=[len(history) - 1 for history in histories])
    return limit_plan(histories, plan, limits)
