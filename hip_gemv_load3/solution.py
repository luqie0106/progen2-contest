"""Load3 (B4) only: route W16A32 Joined, fc_out and out_proj through the HIP GEMV.

Probe 20261104T143626Z: B4 HIP 0.977/0.832/0.371 ms vs Triton 1.377/1.144/0.444 ms per
27-layer sweep; B8 HIP was not faster, so Load2 keeps the accepted Triton kernels.
Same FP16-stored weights; FP32 activations and FP32 FMA accumulation in a fixed order.
"""
from w16a32_outproj.solution import Solution as Accepted
from w16a32.solution import HalfFCOut
from hip_gemv.runtime import gemv, library

HIP_BATCH = 4
JOINED, FC_OUT, OUT_PROJ = 14, 24, 24


class HipFCOut(HalfFCOut):
    def __call__(self, x):
        if x.shape[0] != HIP_BATCH:
            return super().__call__(x)
        import torch
        m = x.shape[0]
        y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
        gemv(x.reshape(m, 6144), self.weight, self.bias, 0, y.view(m, 1536), FC_OUT)
        return y


class Solution(Accepted):
    team_name = 'hip_gemv_load3'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self.hip_library = library()  # hipcc build/load before any generate timer
        self._fixed_fc_out = tuple(HipFCOut(f.weight, f.bias) for f in self._fixed_fc_out)
        self._half_q = tuple(w[:4608] for w in self._half_joined)
        self._half_mlp = tuple(w[4608:] for w in self._half_joined)
        accepted = self._half_out

        def make(original, weight):
            class HipOutProj(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.original, self.half_weight = original, weight

                def forward(self, x):
                    if x.shape[0] != HIP_BATCH:
                        return self.original(x)
                    m = x.shape[0]
                    y = torch.empty((m, 1, 1536), device=x.device, dtype=torch.float32)
                    gemv(x.reshape(m, 1536), self.half_weight, None, 0, y.view(m, 1536), OUT_PROJ)
                    return y
            return HipOutProj()

        self._half_out = tuple(make(fn, fn.half_weight) for fn in accepted)
        for q, mlp in zip(self._half_q, self._half_mlp):
            if not (q.is_contiguous() and mlp.is_contiguous()):
                raise ValueError('Joined FP16 row slices must stay contiguous')
        self._graph = None

    def _half_projection(self, layer, x):
        if x.shape[0] != HIP_BATCH:
            return super()._half_projection(layer, x)
        import torch
        m = x.shape[0]
        flat = x.reshape(m, 1536)
        q = torch.empty((m, 1, 4608), device=x.device, dtype=torch.float32)
        y = torch.empty((m, 1, 6144), device=x.device, dtype=torch.float32)
        gemv(flat, self._half_q[layer], None, 0, q.view(m, 4608), JOINED)
        gemv(flat, self._half_mlp[layer], self._joined_biases[layer], 0, y.view(m, 6144), JOINED)
        return q, y

    @property
    def metadata(self):
        lib = getattr(self, 'hip_library', None) or {}
        return dict(super().metadata, hip_gemv_scope='Load3 B4 Joined/fc_out/out_proj',
                    hip_gemv_so=lib.get('path'), hip_gemv_sha256=lib.get('sha256'))
