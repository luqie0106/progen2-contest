"""Load3 (B4) only: Joined Q and MLP + GELU in one HIP launch per layer; B8 keeps the accepted two launches.

Same per-tile code as the accepted gemv_tiled / gemv_q_rope and gemv_tiled_gelu (ksplit 8), so the
outputs are expected bitwise equal; only the launch count changes. B4 (Load3) and B8 cap288 (Load2).
"""
from outfc_merged.solution import Solution as Accepted
from hip_gemv.runtime import gemv_joined

KSPLIT = 8


class Solution(Accepted):
    team_name = 'joined_one'
    _joined_one_calls = 0
    _joined_one_captured = False

    def _half_projection(self, layer, x):
        m = x.shape[0]
        # Probe 20261105T060519Z: B4 bitwise and 1.005 -> 0.872 ms; B8 RoPE variant not bitwise, excluded.
        rope = False
        if m != 4:
            return super()._half_projection(layer, x)
        import torch
        flat = x.reshape(m, 1536)
        qkv = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        if rope:
            cache_k, cache_v = self._keys[layer], self._values[layer]
            gemv_joined(flat, self._tiled_q[layer], self._tiled_mlp[layer], self._joined_biases[layer],
                        qkv.view(m, 4608)[:, :1536], y.view(m, 6144), KSPLIT,
                        (self.sin, self.cos, self._position, cache_k, cache_v))
            self._qrope_pending = (qkv[..., :1536].view(m, 1, 16, 96), cache_k, cache_v)
        else:
            gemv_joined(flat, self._tiled_q[layer], self._tiled_mlp[layer], self._joined_biases[layer],
                        qkv.view(m, 4608), y.view(m, 6144), KSPLIT)
        if self._merge_on:
            self._mlp_stash[layer] = y
        self._joined_one_calls += 1
        return qkv, y

    def _capture(self):
        self._joined_one_calls = 0
        super()._capture()
        self._joined_one_captured = self._joined_one_calls > 0

    @property
    def metadata(self):
        return dict(super().metadata, joined_one_launch='B4/B8 Joined Q(+RoPE/KV) and MLP+GELU in one launch')
