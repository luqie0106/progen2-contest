"""Current integration plus exact-request Load2/3 fc_out split-K4."""
from load14_load23_scoped.solution import Solution as Integration
from load23_subset.config import enabled
from fc_out_full.fc_callable import FixedFCOut


class Solution(Integration):
    team_name = 'fc_out_current_integration'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._original_fc_out = tuple(p['fc_out'] for p in self._joined_parts)
        self._fixed_fc_out = tuple(FixedFCOut(b.mlp.fc_out.weight, b.mlp.fc_out.bias) for b in self.blocks)
        self._fc_out_enabled = False
        self._fc_request_tokens = 0

    def _bind_fc(self, active):
        if active != self._fc_out_enabled:
            for parts, fn in zip(self._joined_parts, self._fixed_fc_out if active else self._original_fc_out):
                parts['fc_out'] = fn
            self._fc_out_enabled = active
            self._graph = None

    def generate(self, prefixes, max_new_tokens):
        self._fc_request_tokens = int(max_new_tokens)
        # Multi-token Load4 does not call _allocate; restore bindings before it.
        if (len(prefixes), self._fc_request_tokens) not in ((8,256), (4,512)):
            self._bind_fc(False)
        return super().generate(prefixes, max_new_tokens)

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        # Integration prepares its B1 verifier inside super().__init__.
        if hasattr(self, '_fixed_fc_out'):
            self._bind_fc(enabled(batch, capacity, self._fc_request_tokens))

    @property
    def metadata(self):
        return dict(super().metadata, fc_out_experiment='current-integration-splitk4',
                    fc_out_requests=[[8,32,256],[4,32,512]],
                    fc_out_enabled=getattr(self, '_fc_out_enabled', False))
