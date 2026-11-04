"""Opt-in per-request split-K8 selection on the accepted integration."""
from fc_out_integration.solution import Solution as Integration
from fc_out_splitk8_token.solution import FixedFCOut8


class SelectiveSolution(Integration):
    split8_requests = frozenset()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._split8_fc_out = tuple(FixedFCOut8(block.mlp.fc_out.weight, block.mlp.fc_out.bias)
                                    for block in self.blocks)

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        if not hasattr(self, '_split8_fc_out'):
            return
        request = (batch, capacity, self._fc_request_tokens)
        if self._fc_out_enabled:
            selected = self._split8_fc_out if request in self.split8_requests else self._fixed_fc_out
        else:
            selected = self._original_fc_out
        if any(parts['fc_out'] is not fn for parts, fn in zip(self._joined_parts, selected)):
            for parts, fn in zip(self._joined_parts, selected):
                parts['fc_out'] = fn
            self._graph = None


class Load2Solution(SelectiveSolution):
    split8_requests = frozenset(((8, 288, 256),))


class Load3Solution(SelectiveSolution):
    split8_requests = frozenset(((4, 544, 512),))
