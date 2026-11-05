"""Split-KV FP32 decode attention for the Load2 (B8 cap288) and Load3/4-shape (B4 cap544/576) step Graphs.

Probe 20261105T024454Z (27 layers, mean over three lengths): B8 cap288 0.833 -> 0.754 ms (64x4),
B4 cap544 0.938 -> 0.769 ms (64x8). Buffers are allocated during Graph capture like the accepted
kernel's output. Summation order differs from Tile128; the full Token gate decides.
"""
from load1_w16.solution import Solution as Accepted
from attention_split.kernel import attention

# (batch, capacity) -> (tile, splits)
SPLIT = {(8, 288): (64, 4), (4, 544): (64, 8), (4, 576): (64, 8)}


class Solution(Accepted):
    team_name = 'attention_split'

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        config = SPLIT.get((batch, capacity))
        if config is not None:
            tile, splits = config

            def split_attention(q, k, v, visible, scale):
                return attention(q, k, v, self._position, scale=scale, tile=tile, splits=splits)[0]
            self._attention_fn = split_attention
        self._split_config = config

    @property
    def metadata(self):
        return dict(super().metadata, attention_split=dict((str(k), v) for k, v in SPLIT.items()))
