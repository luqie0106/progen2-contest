"""Joined GEMV specialization on the current integrated full-step Graph."""
from cross_module_gemm.solution import Solution as Control


class Solution(Control):
    team_name = 'graph_gemm_specialization'

    def _joined_projection(self, layer, x):
        if x.shape[0] == 8:
            return super()._joined_projection(layer, x)
        from graph_gemm_specialization.kernel import joined_linear
        joined = joined_linear(x, self._joined_weights[layer])
        # Preserve the original packed layout, bias rounding and view ownership.
        return joined[..., :3*self.width], joined[..., 3*self.width:] + self._joined_biases[layer]

    @property
    def metadata(self):
        return dict(super().metadata, gemm_specialization='joined-M1-M4-full-K-four-rows',
                    gemm_acceptance='NOT_TESTED_UNTIL_THIS_RUN_PASSES',
                    decode_path='specialized joined M1/M4; ATen joined M8 / original RoPE / math SDPA / native fc_out')
