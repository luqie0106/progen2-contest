"""Tiled HIP GEMV at B4 (Load3) and B8 (Load2): Joined in-block split, fc_out/out_proj cross-block split.

FP16-stored weights are retiled in place once in __init__ (outside timing); FP32 activations and
FP32 FMA accumulation in a fixed order (differs from the accepted kernels; full Token gate decides).
"""
from hip_gemv_load3.solution import Solution as Accepted, HipFCOut
from hip_gemv.runtime import gemv_tiled, gemv_tiled_bk, gemv_tiled_gelu, tile_weight

# Screen 20261104T152428Z (b64ab21, separate tiled copies): Load3 -6.91%, Load2 +1.01% (mixed mirrors),
# Load1 -2.85% without using the tiled route; this revision retiles in place to keep device memory equal.

# batch -> (cw, cols, ksplit)
TILED_JOINED = {4: (64, 1, 4), 8: (64, 1, 8)}
# Probe 20261105T013912Z cross-block split (ksplit, bsplit): fc_out B4 0.637 / B8 0.732 ms,
# out_proj B4 0.272 / B8 0.317 ms per 27 layers; all deterministic across eager and Graph replay.
BK_FC_OUT = {4: (16, 2), 8: (8, 8)}
BK_OUT_PROJ = {4: (16, 2), 8: (8, 8)}
CW = 64


def retile_inplace(weight):
    """Overwrite the FP16 storage with its tiled layout so no extra device memory stays allocated."""
    import torch
    # Accepted FP16 weights are inference tensors (built under inference_mode); in-place needs it too.
    with torch.inference_mode():
        weight.copy_(tile_weight(weight, CW).view(weight.shape))
    return weight.view(weight.shape[0] // CW, -1)


class TiledFCOut(HipFCOut):
    def __init__(self, weight, bias):
        super().__init__(weight, bias)
        self.tiled = retile_inplace(weight)

    def __call__(self, x):
        config = BK_FC_OUT.get(x.shape[0])
        if config is None:
            raise ValueError('W16 fc_out outside B4/B8; no fallback')
        import torch
        m = x.shape[0]
        y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
        gemv_tiled_bk(x.reshape(m, 6144), self.tiled, self.bias, 0, y.view(m, 1536), *config)
        return y


class Solution(Accepted):
    team_name = 'hip_gemv_tiled_gelu'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        # The untiled FP16 copies are only read by B4/B8 routes, all of which now use the tiled kernel.
        self._fixed_fc_out = tuple(TiledFCOut(f.weight, f.bias) for f in self._fixed_fc_out)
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
                    config = BK_OUT_PROJ.get(x.shape[0])
                    if config is None:
                        raise ValueError('W16 out_proj outside B4/B8; no fallback')
                    m = x.shape[0]
                    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
                    gemv_tiled_bk(x.reshape(m, 1536), self.tiled, None, 0, y.view(m, 1536), *config)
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
        # fc_in bias + gelu_new fused into the epilogue; _joined_tail then skips the activation kernel.
        gemv_tiled_gelu(flat, self._tiled_mlp[layer], self._joined_biases[layer], y.view(m, 6144), config[2])
        return q, y

    def _joined_tail(self, layer, x):
        if self._joined_projection != self._half_projection or x.shape[0] not in TILED_JOINED:
            return super()._joined_tail(layer, x)
        parts = self._joined_parts[layer]
        return parts['dropout'](parts['fc_out'](x))

    @property
    def metadata(self):
        return dict(super().metadata, hip_gemv_tiled_scope='B4/B8 Joined, fc_out and out_proj',
                    tiled_configs=dict(joined=TILED_JOINED, fc_out=BK_FC_OUT, out_proj=BK_OUT_PROJ))
