"""Reuse the existing GEMV only for M1 decode; inherit the original prefill."""
from graph_gemm_specialization.solution import Solution as Previous
from cross_module_gemm.solution import Solution as Control


class Solution(Previous):
    team_name = 'graph_gemm_b1_only'

    def _joined_projection(self, layer, x):
        if x.shape[0] == 1:
            return super()._joined_projection(layer, x)
        return Control._joined_projection(self, layer, x)

    @property
    def metadata(self):
        return dict(super().metadata, gemm_specialization='existing-joined-GEMV-M1-only',
                    decode_path='existing specialized joined M1; original joined M4/M8 / unchanged Graph control')
