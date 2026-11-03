"""Ordinary joined projection+bias F on the current integrated model."""
from long_kv_attention.solution import Solution as Control
from persistent_decode.kernel import project


class Solution(Control):
    team_name = 'joined_bias_f_27layer'

    def _joined_projection(self, layer, x):
        return project(x, self._joined_weights[layer], self._joined_biases[layer],
                       persistent=False)[0]

    @property
    def metadata(self):
        return dict(super().metadata, joined_projection='ordinary-F-168',
                    numerical_acceptance='PENDING_DCU_FULL_TOKEN_GATE')
