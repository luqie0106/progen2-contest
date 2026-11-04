"""Per-load positives only; retain integration K16 on Load1/4."""
from positive_load_candidates.solution import SelectiveSolution


class Solution(SelectiveSolution):
    split8_requests = frozenset(((8, 288, 256), (4, 544, 512)))

    @property
    def metadata(self):
        return dict(super().metadata, per_load_premerge=True,
                    split8_requests=[list(x) for x in sorted(self.split8_requests)])
