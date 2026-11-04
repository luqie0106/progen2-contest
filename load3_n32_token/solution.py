"""Opt-in Load3 N32 projection; all other requests use integration."""
from fc_out_integration.solution import Solution as Integration
from load3_joined_n32.kernel import project
from load23_joined.solution import Solution as Joined


class Solution(Integration):
    def generate(self, prefixes, max_new_tokens):
        if (len(prefixes), int(max_new_tokens)) in ((1, 256), (4, 64)) and getattr(self, '_n32_active', False):
            self._joined_projection = Joined._joined_projection.__get__(self, type(self))
            self._n32_active = False
            self._graph = None
        return super().generate(prefixes, max_new_tokens)

    def _n32_projection(self, layer, x):
        result, self._n32_compiled = project(x, self._joined_weights[layer], self._joined_biases[layer])
        return result

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        active = (batch, capacity, getattr(self, '_fc_request_tokens', 0)) == (4, 544, 512)
        if active != getattr(self, '_n32_active', False):
            self._graph = None
        self._n32_active = active
        if active:
            self._joined_projection = self._n32_projection
