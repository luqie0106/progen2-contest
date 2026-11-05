"""Tiled HIP GEMV for Joined and out_proj at B4 (Load3) and B8 (Load2); fc_out unchanged.

Probe 20261104T151932Z (27-layer sweep, ms): Joined B4 1.016->0.904, B8 Triton 1.404->1.090;
out_proj B4 0.378->0.293, B8 Triton 0.460->0.450. fc_out tiled was not faster, so it keeps the
accepted routes. Tiled FP16 weights are repacked once in __init__ (outside timing); FP32
activations and FP32 FMA accumulation in a fixed order (differs from the untiled kernel).
"""
from hip_gemv_load3.solution import Solution as Accepted
from hip_gemv.runtime import gemv_tiled, tile_weight

# Screen 20261104T152428Z (b64ab21, separate tiled copies): Load3 -6.91%, Load2 +1.01% (mixed mirrors),
# Load1 -2.85% without using the tiled route; this revision retiles in place to keep device memory equal.

# batch -> (cw, cols, ksplit)
TILED_JOINED = {4: (64, 1, 4), 8: (64, 1, 8)}
TILED_OUT_PROJ = {4: (64, 1, 16), 8: (64, 1, 16)}
CW = 64


def retile_inplace(weight):
    """Overwrite the FP16 storage with its tiled layout so no extra device memory stays allocated."""
    import torch
    # Accepted FP16 weights are inference tensors (built under inference_mode); in-place needs it too.
    with torch.inference_mode():
        weight.copy_(tile_weight(weight, CW).view(weight.shape))
    return weight.view(weight.shape[0] // CW, -1)


class Solution(Accepted):
    team_name = 'hip_gemv_tiled'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        # The untiled FP16 copies are only read by B4/B8 routes, all of which now use the tiled kernel.
        self._tiled_q = tuple(retile_inplace(w) for w in self._half_q)
        self._tiled_mlp = tuple(retile_inplace(w) for w in self._half_mlp)
        accepted = self._half_out

        def make(routed):
            class TiledOutProj(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.routed = routed
                    self.tiled = retile_inplace(routed.half_weight)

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
        return dict(super().metadata, hip_gemv_tiled_scope='B4/B8 Joined and out_proj',
                    tiled_configs=dict(joined=TILED_JOINED, out_proj=TILED_OUT_PROJ))
