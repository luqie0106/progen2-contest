"""One request-shape dispatcher for the validated K16 and attention candidates."""
from multi_token_verification.batched import Solution as MultiToken
from cap288_effective_length.solution import Solution as Attention


def route(batch, count):
    return 'multi-k16' if (batch, count) in ((1,256), (4,64)) else 'single-graph'


class Solution(MultiToken, Attention):
    team_name = 'load14_multi_token_attention'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_k = 16
        self.profile_iterations = False
        self._last_route = 'unallocated'
        # All reachable query/GELU shapes compile before generation timers.
        self.prepare_verifier(16)
        self.prepare_rows(4, 576, max_k=16)

    def generate(self, prefixes, max_new_tokens):
        prefixes = self._check_prefixes(prefixes)
        count = int(max_new_tokens)
        self._last_route = route(len(prefixes), count)
        if self._last_route == 'multi-k16':
            return MultiToken.generate(self, prefixes, count)
        return Attention.generate(self, prefixes, count)

    def route_diagnostics(self):
        if self._last_route == 'multi-k16':
            metrics = self.take_metrics()
            keys = self._keys if self._metrics_batch == 1 else self._row_keys
            values = self._values if self._metrics_batch == 1 else self._row_values
            return dict(route=self._last_route, metrics=metrics, capture_count=self._capture_count,
                        kv_pointers=[t.data_ptr() for t in (*keys, *values)])
        return dict(route=self._last_route, graph=Attention.diagnostics(self))

    @property
    def metadata(self):
        return dict(super().metadata, strategy_dispatch='public-(B,G)',
                    multi_token_requests=[[1,256],[4,64]], multi_token_k=16,
                    verification_attention='existing-FP32-math-SDPA')
