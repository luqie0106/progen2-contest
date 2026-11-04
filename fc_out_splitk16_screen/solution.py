"""Opt-in fixed split-K16 for the existing Load2/3 fc_out routes."""
from fc_out_integration.solution import Solution as Integration
from fc_out_splitk16_screen.kernel import project


class FixedFCOut16:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias
        self.compiled = None

    def __call__(self, x):
        y, self.compiled = project(x, self.weight, self.bias)
        return y


class Solution(Integration):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_fc_out = tuple(FixedFCOut16(block.mlp.fc_out.weight, block.mlp.fc_out.bias)
                                   for block in self.blocks)
