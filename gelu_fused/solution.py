"""Fuse fc_in bias + gelu_new into the tiled Joined MLP epilogue at B4/B8.

Probe 20261105T020137Z: fused 0.654/0.817 ms vs separate GEMV + Triton GELU 0.732/0.895 ms
(B4/B8, 27 layers). Not bitwise: up to 342 of 49152 values differ by <=2.4e-7 (tanh/contraction
differences vs Triton); the full Token gate decides. FP32 compute throughout.
"""
from hip_gemv_load2.solution import Solution as Accepted, TILED_JOINED
from hip_gemv.runtime import gemv_tiled, gemv_tiled_gelu


class Solution(Accepted):
    team_name = 'gelu_fused'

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
        gemv_tiled_gelu(flat, self._tiled_mlp[layer], self._joined_biases[layer], y.view(m, 6144), config[2])
        return q, y

    def _joined_tail(self, layer, x):
        # Activation already applied in the projection epilogue for the fused route only.
        if self._joined_projection != self._half_projection or x.shape[0] not in TILED_JOINED:
            return super()._joined_tail(layer, x)
        parts = self._joined_parts[layer]
        return parts['dropout'](parts['fc_out'](x))

    @property
    def metadata(self):
        return dict(super().metadata, fused_gelu='B4/B8 Joined MLP epilogue')
