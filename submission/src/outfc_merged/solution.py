"""Load2/3 (B8/B4 step Graphs): out_proj and fc_out (+ bias) in one two-segment tiled_bk launch.

Probe 20261105T054720Z (27 layers): B4 0.982 -> 0.744 ms (16x6), B8 1.140 -> 0.871 ms (8x10) versus
two tiled_bk launches plus their add; deterministic. The merged out_proj returns attention + MLP
output; the step's MLP tail then returns a persistent zero tensor, so the compiled residual tail
computes (sum + 0) + h. Only active while the Load2/3 step Graph is captured. Summation order
differs from the accepted path; the full Token gate decides.
"""
from load4_oneshot.solution import Solution as Accepted
from hip_gemv.runtime import gemv_tiled_bk2

MERGED = {4: (16, 6), 8: (8, 10)}


class Solution(Accepted):
    team_name = 'outfc_merged'

    def __init__(self, *args, **kwargs):
        self._merge_on = False
        self._mlp_stash = {}
        super().__init__(*args, **kwargs)
        import torch
        owner = self
        fc = self._fixed_fc_out

        class MergedOutProj(torch.nn.Module):
            def __init__(self, layer, tiled):
                super().__init__()
                self.layer, self.tiled = layer, tiled

            def forward(self, x):
                m = x.shape[0]
                config = MERGED.get(m)
                if not owner._merge_on or config is None:
                    raise ValueError('Merged out_proj outside the B4/B8 step Graph; no fallback')
                y = owner._mlp_stash.pop(self.layer)
                out = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
                gemv_tiled_bk2(x.reshape(m, 1536), self.tiled, y.reshape(m, 6144), fc[self.layer].tiled,
                               fc[self.layer].bias, out.view(m, 1536), *config)
                return out

        self._half_out = tuple(MergedOutProj(i, o.tiled) for i, o in enumerate(self._half_out))
        with torch.inference_mode():
            self._merge_zeros = {m: torch.zeros((m, 1, 1536), device=self.device, dtype=torch.float32)
                                 for m in MERGED}
        self._graph = None
        self._merged_captured = False

    def _half_projection(self, layer, x):
        q, y = super()._half_projection(layer, x)
        if self._merge_on:
            self._mlp_stash[layer] = y
        return q, y

    def _joined_tail(self, layer, x):
        if self._merge_on:
            if layer in self._mlp_stash:
                raise ValueError('Merged out_proj did not consume the MLP input')
            return self._merge_zeros[x.shape[0]]
        return super()._joined_tail(layer, x)

    def _capture(self):
        self._merge_on = bool(self._fc_out_enabled and self._key[0] in MERGED)
        self._mlp_stash.clear()
        try:
            super()._capture()
        finally:
            self._merged_captured = self._merge_on
            self._merge_on = False
            self._mlp_stash.clear()

    @property
    def metadata(self):
        return dict(super().metadata, outfc_merged=dict((str(k), v) for k, v in MERGED.items()))
