"""Ordinary (168 independent tiles) projection fusion; not persistent P80."""
from long_kv_attention.solution import Solution as Control
from persistent_decode.kernel import project


class Solution(Control):
    team_name = 'load23_ordinary_joined_fusion'

    def _joined_projection(self, layer, x):
        return project(x, self._joined_weights[layer], self._joined_biases[layer],
                       persistent=False, workers=168)[0]

    @property
    def metadata(self):
        return dict(super().metadata, load23_variant='joined', workers=168,
                    numerical_acceptance='PENDING_NEW_FULL_TOKEN_GATE')
