"""Load1: width-17 verifier Graph re-captured with FP16-weight tiled HIP Joined, fc_out and out_proj.

Probe 20261105T022104Z (M=17, 27 layers): Joined 5.52->2.38 ms, fc_out 2.68->1.61 ms,
out_proj 1.15->0.69 ms. Reuses the Load2/3 tiled FP16 weights (no extra device memory); the
replacements exist only while the Load1 verifier Graph is warmed and captured, so prefill,
Load4 and Load2/3 keep their routes. FP32 activations and FP32 FMA accumulation.
"""
from gelu_fused.solution import Solution as Accepted
from hip_gemv.runtime import gemv_tiled, gemv_tiled_bk

VERIFY_ROWS = 17
JOINED_KSPLIT = 4
BK = (4, 8)


class Solution(Accepted):
    team_name = 'load1_w16'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The accepted verifier Graph was captured before tiled weights existed; re-capture it.
        self._load1_w16_captured = False
        self._verify_graphs.pop((1, 288))
        self._prepare_verify_graph(1, 288)
        self._load1_w16_captured = True

    def _w16_modules(self):
        import torch
        tiled_fc = [f.tiled for f in self._fixed_fc_out]
        fc_bias = [f.bias for f in self._fixed_fc_out]
        tiled_out = [f.tiled for f in self._half_out]

        def flat(x, k):
            if x.dim() != 3 or x.shape[0] * x.shape[1] != VERIFY_ROWS or x.shape[2] != k or not x.is_contiguous():
                raise ValueError('Load1 W16 verifier expects contiguous [1, 17, K]; no fallback')
            return x.view(VERIFY_ROWS, k)

        class OutProj(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer

            def forward(self, x):
                y = torch.empty((*x.shape[:2], 1536), device=x.device, dtype=torch.float32)
                gemv_tiled_bk(flat(x, 1536), tiled_out[self.layer], None, 0, y.view(VERIFY_ROWS, 1536), *BK)
                return y

        class FCOut(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer

            def forward(self, x):
                y = torch.empty((*x.shape[:2], 1536), device=x.device, dtype=torch.float32)
                gemv_tiled_bk(flat(x, 6144), tiled_fc[self.layer], fc_bias[self.layer], 0,
                              y.view(VERIFY_ROWS, 1536), *BK)
                return y

        layers = {id(w): i for i, w in enumerate(self._joined_weights)}

        def project(x, weight, bias, width):
            layer = layers[id(weight)]
            if bias is not self._joined_biases[layer] or width != 1536:
                raise ValueError('Unexpected Joined projection binding')
            q = torch.empty((*x.shape[:2], 4608), device=x.device, dtype=torch.float32)
            m = torch.empty((*x.shape[:2], 6144), device=x.device, dtype=torch.float32)
            rows = flat(x, 1536)
            gemv_tiled(rows, self._tiled_q[layer], None, 0, q.view(VERIFY_ROWS, 4608), 64, 1, JOINED_KSPLIT)
            gemv_tiled(rows, self._tiled_mlp[layer], bias, 0, m.view(VERIFY_ROWS, 6144), 64, 1, JOINED_KSPLIT)
            return q, m

        return project, [OutProj(i) for i in range(len(self.blocks))], [FCOut(i) for i in range(len(self.blocks))]

    def _prepare_verify_graph(self, batch, capacity):
        if not hasattr(self, '_tiled_q'):
            return super()._prepare_verify_graph(batch, capacity)
        import cross_module_gemm.core as core
        project, outs, fcs = self._w16_modules()
        original = (core.project, [b.attn.out_proj for b in self.blocks], [b.mlp.fc_out for b in self.blocks])
        core.project = project
        for block, o, f in zip(self.blocks, outs, fcs):
            block.attn.out_proj, block.mlp.fc_out = o, f
        try:
            return super()._prepare_verify_graph(batch, capacity)
        finally:
            core.project = original[0]
            for block, o, f in zip(self.blocks, original[1], original[2]):
                block.attn.out_proj, block.mlp.fc_out = o, f

    @property
    def metadata(self):
        return dict(super().metadata, load1_w16='width-17 verifier Graph: tiled HIP Joined/fc_out/out_proj')
