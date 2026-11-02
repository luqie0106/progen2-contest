"""Use two buckets only for the shape with verified full-generation benefit."""
from full_step_graph.solution import Solution as FixedGraph
from graph_kv_bucketing.solution import Solution as TwoBuckets


class Solution(TwoBuckets):
    team_name = 'graph_kv_b4_long_only_experiment'

    @property
    def metadata(self):
        return dict(super().metadata, bucket_route='B4/P32/G512 only',
                    bucket_route_active=getattr(self,'_bucket_enabled',False),
                    graph_fallback=False)

    def generate(self, prefixes, max_new_tokens):
        prefixes=self._check_prefixes(prefixes)
        # Dispatch uses request shape, never token contents or expected outputs.
        enabled=(len(prefixes)==4 and int(max_new_tokens)==512
                 and all(len(self.tokenizer.encode(p).ids)==32 for p in prefixes))
        if enabled!=getattr(self,'_bucket_enabled',None):
            # Same allocation shape can describe different P/G pairs. Never
            # reuse a graph captured for the other route merely because C matches.
            self._graph=None
            self._key=None
            self._short_graph=None
            self._bucket_logits={}
        self._bucket_enabled=enabled
        if enabled:return TwoBuckets.generate(self,prefixes,max_new_tokens)
        return FixedGraph.generate(self,prefixes,max_new_tokens)

    def _allocate(self,batch,capacity):
        return TwoBuckets._allocate(self,batch,capacity)

    def _step(self):
        if self._bucket_enabled:return TwoBuckets._step(self)
        return FixedGraph._step(self)

    def _capture(self):
        if self._bucket_enabled:return TwoBuckets._capture(self)
        return FixedGraph._capture(self)

    def diagnostics(self):
        if self._bucket_enabled:
            result=TwoBuckets.diagnostics(self)
        else:
            result=FixedGraph.diagnostics(self)
        return dict(result,bucket_route_active=self._bucket_enabled,
                    bucket_route='B4/P32/G512 only')
