"""Keep Load1/4 multi-token; add the reviewed Joined F168 only on Load2/3."""
from load14_multi_token_attention.solution import Solution as Routed
from load23_scoped.solution import Solution as Scoped


class Solution(Routed, Scoped):
    team_name = 'load14_multi_token_load23_scoped'

    @property
    def metadata(self):
        return dict(super().metadata,
                    combination='load14-multi-token-load23-scoped',
                    scope_execution='new-combination-pending-four-load-validation')
