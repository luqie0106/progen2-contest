"""Opt-in only. UNTESTED until full public Token and Graph gates pass."""
from long_kv_attention.solution import Solution as Control
from persistent_decode.kernel import project


class Solution(Control):
    team_name = 'persistent_decode_experiment'

    def _joined_projection(self, layer, x):
        return project(x, self._joined_weights[layer], self._joined_biases[layer])[0]

    @property
    def metadata(self):
        return dict(super().metadata, persistent_joined_projection=True,
                    persistent_workers=80, numerical_acceptance='UNTESTED')
