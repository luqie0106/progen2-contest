"""Load3 (B4 cap544): one-launch Joined also applies RoPE and writes K/V, as B8 cap288 already does.

The step's later _rope_cache call returns the already rotated q (b8_qrope wrapper). Requires the
probe's B4_rope row to be bitwise equal to tiled GEMV + Triton _rope_cache. Load2 unchanged.
"""
from joined_one.solution import Solution as Accepted
from hip_gemv.runtime import gemv_joined

KSPLIT = 8
KEY = (4, 544)


class Solution(Accepted):
    team_name = 'joined_b4_rope'

    def _half_projection(self, layer, x):
        m = x.shape[0]
        if m != 4 or self._key != KEY:
            return super()._half_projection(layer, x)
        import torch
        flat = x.reshape(m, 1536)
        qkv = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        cache_k, cache_v = self._keys[layer], self._values[layer]
        gemv_joined(flat, self._tiled_q[layer], self._tiled_mlp[layer], self._joined_biases[layer],
                    qkv.view(m, 4608)[:, :1536], y.view(m, 6144), KSPLIT,
                    (self.sin, self.cos, self._position, cache_k, cache_v))
        self._qrope_pending = (qkv[..., :1536].view(m, 1, 16, 96), cache_k, cache_v)
        if self._merge_on:
            self._mlp_stash[layer] = y
        self._joined_one_calls += 1
        self._b4_rope_calls += 1
        return qkv, y

    def _capture(self):
        self._b4_rope_calls = 0
        super()._capture()
        self._b4_rope_captured = self._b4_rope_calls > 0

    _b4_rope_calls = 0
    _b4_rope_captured = False

    @property
    def metadata(self):
        return dict(super().metadata, joined_b4_rope='B4 cap544 one-launch Joined with RoPE + KV stores')
