"""Candidate: accepted W16A32+Load1 Graph, plus W16A32 out_proj in Load2/3 Graphs.

Only the Load2/3 single-step Graph capture sees the FP16-weight out_proj; the
original module is restored right after capture, so prefill, verifiers and
other requests keep the FP32 nn.Linear.
"""
from w16a32_load1_graph.solution import Solution as Accepted
from w16a32.kernel import out_proj


def _module(weight):
    import torch

    class HalfOutProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.half_weight = weight
            self.compiled = None

        def forward(self, x):
            y, self.compiled = out_proj(x, self.half_weight)
            return y

    return HalfOutProj()


class Solution(Accepted):
    team_name = 'w16a32_outproj'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        with torch.inference_mode():
            self._half_out = tuple(_module(b.attn.out_proj.weight.to(torch.float16).contiguous())
                                   for b in self.blocks)
        self._out_captured = False
        self._graph = None

    def _capture(self):
        active = getattr(self, '_half_out', None) is not None and self._fc_out_enabled
        originals = [b.attn.out_proj for b in self.blocks]
        if active:
            for block, fn in zip(self.blocks, self._half_out):
                block.attn.out_proj = fn
        try:
            super()._capture()
        finally:
            for block, module in zip(self.blocks, originals):
                block.attn.out_proj = module
        self._out_captured = active

    @property
    def metadata(self):
        return dict(super().metadata, w16a32_out_proj='load2/3 single-step Graph only')
