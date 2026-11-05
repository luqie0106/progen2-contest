"""B8 (Load2) Joined Q GEMV with RoPE and K/V cache stores fused into its epilogue.

Probe 20261105T032830Z: mode 0 bitwise equal to tiled GEMV + _rope_cache for q, k and v at
positions 0/31/287; 27-layer sweep 0.745 -> 0.670 ms. The step's later _rope_cache call returns the
already rotated q for this layer instead of launching the Triton kernel. B4 and Load1/4 unchanged.
"""
from b4_ks8.solution import Solution as Accepted
from hip_gemv.runtime import gemv_q_rope, gemv_tiled_gelu

FUSED_BATCH = 8
KSPLIT = 8


class Solution(Accepted):
    team_name = 'b8_qrope'

    def __init__(self, *args, **kwargs):
        self._qrope_layer = None
        super().__init__(*args, **kwargs)
        accepted = self._rope_cache

        def rope_cache(q, k, v, sin, cos, position, cache_k, cache_v):
            pending, self._qrope_pending = self._qrope_pending, None
            if pending is None:
                return accepted(q, k, v, sin, cos, position, cache_k, cache_v)
            if pending[1] is not cache_k or pending[2] is not cache_v:
                raise ValueError('Fused Q+RoPE cache binding differs; no fallback')
            return pending[0]
        self._qrope_pending = None
        self._rope_cache = rope_cache
        # gemv_q_rope indexes sin/cos as contiguous [max_len, rotary]; refuse any other table layout.
        for table in (self.sin, self.cos):
            if table.dim() != 2 or not table.is_contiguous() or table.shape[1] % 2 or table.shape[1] > 96:
                raise ValueError('Unexpected RoPE table layout %s; no fallback' % (tuple(table.shape),))

    def _half_projection(self, layer, x):
        if x.shape[0] != FUSED_BATCH or self._key != (FUSED_BATCH, 288):
            return super()._half_projection(layer, x)
        import torch
        m = x.shape[0]
        flat = x.reshape(m, 1536)
        qkv = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        cache_k, cache_v = self._keys[layer], self._values[layer]
        gemv_q_rope(flat, self._tiled_q[layer], self.sin, self.cos, self._position,
                    qkv.view(m, 4608)[:, :1536], cache_k, cache_v, KSPLIT)
        gemv_tiled_gelu(flat, self._tiled_mlp[layer], self._joined_biases[layer], y.view(m, 6144), KSPLIT)
        self._qrope_pending = (qkv[..., :1536].view(m, 1, 16, 96), cache_k, cache_v)
        return qkv, y

    @property
    def metadata(self):
        return dict(super().metadata, b8_qrope_fused=True)
