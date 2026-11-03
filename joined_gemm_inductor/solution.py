"""Phase-2 candidate (DRAFT — enable only after Phase-1 confirms a positive A/B signal).

Replace ONLY the joined projection GEMM with Inductor max-autotune, keeping the
frozen full-step Graph, static KV, Attention, RoPE and native MLP unchanged.
`_joined_projection` routes `F.linear(x, W)` through a `torch.compile(mode='max-autotune')`
GEMM; the slice and fc_in bias add stay eager. The weight is passed as an argument
so one compiled graph serves all 27 layers (identical [10752,1536] shape). Inductor
cudagraphs is disabled to keep the outer full-step Graph capture clean. Warmup
(compile + autotune) happens in __init__, before any generate/capture.
"""
import torch
from torch.nn import functional as F

from cross_module_gemm.solution import Solution as Control


def _linear(x, W):
    return F.linear(x, W)


class Solution(Control):
    team_name = 'joined_gemm_inductor'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from tools.bench_joined_gemm_inductor import compile_options
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        options, _ = compile_options()
        self._compiled_linear = torch.compile(_linear, fullgraph=True,
                                              dynamic=False, options=options)
        # Compile + autotune entirely before any generate/Graph capture.
        with torch.inference_mode():
            for batch in (1, 4, 8):
                x = torch.zeros((batch, 1, self.width), device=self.device, dtype=torch.float32)
                self._compiled_linear(x, self._joined_weights[0])
            torch.cuda.synchronize(self.device)

    def _joined_projection(self, layer, x):
        joined = self._compiled_linear(x, self._joined_weights[layer])
        return joined[..., :3*self.width], joined[..., 3*self.width:] + self._joined_biases[layer]

    @property
    def metadata(self):
        return dict(super().metadata,
                    joined_gemm='inductor-max-autotune',
                    numerical_acceptance='PENDING_REAL_DCU_TOKEN_AND_GRAPH')
