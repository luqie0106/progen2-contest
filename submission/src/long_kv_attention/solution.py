"""Long-cache candidate; retain the existing capacity-288 route unchanged."""
from attention_cap288.solution import Solution as Control
from long_kv_attention.kernel import attention


class Solution(Control):
    team_name = 'long_kv_attention_candidate'

    def _long_attention(self, q, k, v, visible, scale):
        return attention(q, k, v, self._position, scale=scale, tile=128)[0]

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        if batch == 4 and capacity in (544, 576):
            self._attention_fn = self._long_attention
            self._step = self._fused_step

    @property
    def metadata(self):
        key = getattr(self, '_key', None)
        route = 'unallocated' if key is None else ('long-tile128' if key == (4, 544) or key == (4, 576)
                                                    else 'cap288' if key[1] == 288 else 'math')
        return dict(super().metadata, long_kv_attention_route=route,
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
