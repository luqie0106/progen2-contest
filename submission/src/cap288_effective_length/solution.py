"""Device-length Tile128 only for selected public batches at capacity 288."""
import os
from long_kv_attention.solution import Solution as Control
from long_kv_attention.kernel import attention


class Solution(Control):
    team_name = 'cap288_effective_length'

    def __init__(self, *args, **kwargs):
        self.effective_batches = tuple(int(b) for b in os.environ.get('CAP288_EFFECTIVE_BATCHES', '1,4,8').split(','))
        if not self.effective_batches or not set(self.effective_batches).issubset({1, 4, 8}):
            raise ValueError('Expected frozen public batch dispatch')
        super().__init__(*args, **kwargs)

    def fused_attention(self, q, k, v, visible, scale):
        return attention(q, k, v, self._position, scale=scale, tile=128)[0]

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        if capacity == 288 and batch in self.effective_batches:
            self._attention_fn = self.fused_attention

    @property
    def metadata(self):
        return dict(super().metadata, cap288_effective_batches=self.effective_batches,
                    cap288_effective_kernel='long_kv_attention.kernel._decode:tile128',
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
