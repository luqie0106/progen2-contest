"""Request-local K caps driven only by already verified candidate acceptance."""


class AdaptiveK:
    def __init__(self, batch):
        self.caps = [16] * batch
        self.cooldown = [0] * batch

    def limits(self):
        return [0 if cooldown else cap for cap, cooldown in zip(self.caps, self.cooldown)]

    def observe(self, rows):
        for index, row in enumerate(rows):
            if not row['active']:
                continue
            if self.cooldown[index]:
                self.cooldown[index] -= 1
                continue
            proposed, accepted = row['candidates'], row['accepted']
            if not proposed:
                continue
            if accepted == 0:
                self.caps[index] = 4
                self.cooldown[index] = 4
            elif accepted == proposed:
                self.caps[index] = min(16, 2 * self.caps[index])
            elif accepted < 4:
                self.caps[index] = 4
            elif accepted < 8:
                self.caps[index] = 8
            else:
                self.caps[index] = 16


class WideAdaptiveK(AdaptiveK):
    """Start small; widen only after exact acceptance observed in this request."""
    def __init__(self, batch):
        super().__init__(batch)
        self.caps = [4] * batch

    def observe(self, rows):
        previous = list(self.caps)
        super().observe(rows)
        for index, row in enumerate(rows):
            if row['active'] and row['candidates'] and row['accepted'] == row['candidates']:
                self.caps[index] = min(64, 2 * previous[index])


class WideBackoffK(WideAdaptiveK):
    """Increase per-row cooldown after consecutive verified zero matches."""
    def __init__(self, batch):
        super().__init__(batch)
        self.misses = [0] * batch

    def observe(self, rows):
        previous_cooldown = list(self.cooldown)
        super().observe(rows)
        for index, row in enumerate(rows):
            if not row['active'] or previous_cooldown[index] or not row['candidates']:
                continue
            if row['accepted']:
                self.misses[index] = 0
            else:
                self.misses[index] = min(4, self.misses[index] + 1)
                self.cooldown[index] = 4 << (self.misses[index] - 1)


def limit_plan(histories, plan, limits):
    """Truncate existing request-history proposals, then rebuild padding."""
    plan['candidates'] = [candidates[:limit] for candidates, limit in zip(plan['candidates'], limits)]
    plan['sizes'] = [len(row) + 1 for row in plan['candidates']]
    width = max(plan['sizes'])
    plan['inputs'] = [[history[-1]] + candidates + [0] * (width - size)
                      for history, candidates, size in zip(histories, plan['candidates'], plan['sizes'])]
    return plan


def graph_width(size):
    if size < 1 or size > 65:
        raise ValueError('Verification input width must be in 1..65')
    for width in (1, 5, 9, 17, 33, 65):
        if size <= width:
            return width
