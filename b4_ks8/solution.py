"""B4 (Load3) Joined Q and fused MLP+GELU tiled GEMV at ksplit 8 instead of 4.

Probe 20261105T032830Z (27 layers): B4 Joined-Q tiled ksplit 8 0.559 ms vs ksplit 4 0.690 ms.
Same weights and kernels; only the in-block K split (summation grouping) changes, so the full
Token gate decides. B8 and every other route are unchanged.
"""
from attention_split.solution import Solution as Accepted
from hip_gemv.runtime import gemv_tiled, gemv_tiled_gelu

B4_KSPLIT = 8


class Solution(Accepted):
    team_name = 'b4_ks8'

    def _half_projection(self, layer, x):
        if x.shape[0] != 4:
            return super()._half_projection(layer, x)
        import torch
        m = x.shape[0]
        flat = x.reshape(m, 1536)
        q = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        gemv_tiled(flat, self._tiled_q[layer], None, 0, q.view(m, 4608), 64, 1, B4_KSPLIT)
        gemv_tiled_gelu(flat, self._tiled_mlp[layer], self._joined_biases[layer], y.view(m, 6144), B4_KSPLIT)
        return q, y

    @property
    def metadata(self):
        return dict(super().metadata, b4_joined_ksplit=B4_KSPLIT)
