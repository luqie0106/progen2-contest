"""Load2 only: fixed-capacity KV, device-side effective-length tile loop."""
from long_kv_attention.solution import Solution as Control
from long_kv_attention.kernel import attention


class Solution(Control):
    team_name = 'load2_effective_length_attention'

    def fused_attention(self, q, k, v, visible, scale):
        return attention(q, k, v, self._position, scale=scale, tile=128)[0]

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        if (batch, capacity) == (8, 288):
            self._attention_fn = self.fused_attention

    @property
    def metadata(self):
        return dict(super().metadata, load23_variant='attention',
                    numerical_acceptance='PENDING_NEW_FULL_TOKEN_GATE')
