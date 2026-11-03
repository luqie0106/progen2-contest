"""New candidate: select the original or F168 projection before Graph capture."""
from load23_attention.solution import Solution as Attention
from load23_joined.solution import Solution as Joined
from long_kv_attention.solution import Solution as Control
from load23_scoped.config import JOINED_SHAPES


class Solution(Attention):
    team_name = 'load23_scoped_joined_premerge'

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        projection = Joined._joined_projection if (batch, capacity) in JOINED_SHAPES else Control._joined_projection
        self._joined_projection = projection.__get__(self, type(self))

    @property
    def metadata(self):
        key = getattr(self, '_key', None)
        return dict(super().metadata, load23_variant='scoped', workers=168,
                    joined_shapes=sorted(JOINED_SHAPES),
                    joined_route='unallocated' if key is None else 'F168' if key in JOINED_SHAPES else 'original',
                    numerical_acceptance='PENDING_NEW_SCOPED_FULL_TOKEN_GATE')
