"""Load3-only fallback: tiled HIP GEMV for Joined and out_proj at B4; Load2 and fc_out unchanged.

Probe 20261104T151932Z (27-layer sweep, ms): Joined B4 1.016->0.904, out_proj B4 0.378->0.293.
Screen 20261104T152428Z (b64ab21, B4+B8): Load3 -6.91% strictly separated, Load2 +1.01% mixed.
Tiled FP16 copies are built once in __init__ (outside timing); FP32 activations and FP32 FMA
accumulation in a fixed order (differs from the untiled kernel).
"""
from hip_gemv_load3.solution import Solution as Accepted
from hip_gemv.runtime import gemv_tiled, tile_weight

# batch -> (cw, cols, ksplit)
TILED_JOINED = {4: (64, 1, 4)}
TILED_OUT_PROJ = {4: (64, 1, 16)}
CW = 64


class Solution(Accepted):
    team_name = 'hip_gemv_tiled_load3'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        # Load3-only: Load2 Triton still reads the untiled FP16 weights, so B4 uses separate tiled copies.
        self._tiled_q = tuple(tile_weight(w, CW) for w in self._half_q)
        self._tiled_mlp = tuple(tile_weight(w, CW) for w in self._half_mlp)
        accepted = self._half_out

        def make(routed):
            class TiledOutProj(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.routed = routed
                    self.tiled = tile_weight(routed.half_weight, CW)

                def forward(self, x):
                    config = TILED_OUT_PROJ.get(x.shape[0])
                    if config is None:
                        return self.routed(x)
                    m = x.shape[0]
                    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
                    gemv_tiled(x.reshape(m, 1536), self.tiled, None, 0, y.view(m, 1536), *config)
                    return y
            return TiledOutProj()

        self._half_out = tuple(make(fn) for fn in accepted)
        self._graph = None

    def _half_projection(self, layer, x):
        config = TILED_JOINED.get(x.shape[0])
        if config is None:
            return super()._half_projection(layer, x)
        import torch
        m = x.shape[0]
        flat = x.reshape(m, 1536)
        q = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        gemv_tiled(flat, self._tiled_q[layer], None, 0, q.view(m, 4608), *config)
        gemv_tiled(flat, self._tiled_mlp[layer], self._joined_biases[layer], 0, y.view(m, 6144), *config)
        return q, y

    @property
    def metadata(self):
        return dict(super().metadata, hip_gemv_tiled_scope='B4 Joined and out_proj',
                    tiled_configs=dict(joined=TILED_JOINED, out_proj=TILED_OUT_PROJ))
