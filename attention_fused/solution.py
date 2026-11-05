"""Load2/3: split-KV decode attention in one launch (last-arriving split runs the combine).

Same split/combine arithmetic and (tile, splits) as attention_split; requires the probe to show
bitwise equality. The per-(b, h) int32 counter is allocated once per (batch, capacity) outside any
Graph capture and is reset by the combining program.
"""
from joined_b4_rope.solution import Solution as Accepted
from attention_fused.kernel import attention


class Solution(Accepted):
    team_name = 'attention_fused'

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        config = self._split_config
        self._attn_fused_active = False
        if config is not None:
            import torch
            tile, splits = config
            # _allocate runs on every generate; a captured Graph keeps the first counter's address,
            # so the buffer must persist per shape rather than be reallocated.
            counters = self.__dict__.setdefault('_attn_counters', {})
            if (batch, capacity) not in counters:
                counters[(batch, capacity)] = torch.zeros(batch * self.heads, dtype=torch.int32, device=self.device)
            counter = counters[(batch, capacity)]

            def fused_attention(q, k, v, visible, scale):
                return attention(q, k, v, self._position, counter, scale=scale, tile=tile, splits=splits)[0]
            self._attention_fn = fused_attention
            self._attn_fused_active = True

    _attn_fused_active = False

    @property
    def metadata(self):
        return dict(super().metadata, attention_fused='split-KV attention with in-kernel combine')
