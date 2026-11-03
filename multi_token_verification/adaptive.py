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
