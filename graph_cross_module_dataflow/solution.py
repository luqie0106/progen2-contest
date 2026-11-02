"""One incremental candidate over the frozen direct-RoPE/KV Graph control."""
from graph_dataflow_fusion.solution import Solution as Control


class Solution(Control):
    team_name = 'graph_cross_module_dataflow'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        from graph_cross_module_dataflow.kernel import bias_gelu
        self._bias_gelu = bias_gelu
        if any(type(parts['act']).__name__ != 'FusedNewGELU' for parts in self._joined_parts):
            raise ValueError('Expected the current custom GELU control')
        with torch.inference_mode():
            for batch in (1, 4, 8):
                packed = torch.zeros((batch, 1, 7*self.width), device=self.device)
                self._bias_gelu(packed[..., 3*self.width:], self._joined_biases[0])
            torch.cuda.synchronize(self.device)

    def _joined_projection(self, layer, x):
        from torch.nn import functional as F
        joined = F.linear(x, self._joined_weights[layer])
        return joined[..., :3*self.width], joined[..., 3*self.width:]

    def _joined_tail(self, layer, x):
        parts = self._joined_parts[layer]
        activated = self._bias_gelu(x, self._joined_biases[layer])
        return parts['dropout'](parts['fc_out'](activated))

    @property
    def metadata(self):
        return dict(super().metadata, graph_dataflow_candidate='joined-slice-bias-gelu',
                    decode_path='unchanged joined GEMM / direct RoPE-KV / math SDPA / strided bias-GELU / native fc_out',
                    numerical_acceptance='PENDING_REAL_DCU')
