"""Attention+Joined control limited to Load2/3; original Load1/4 paths."""
from load23_attention.solution import Solution as Attention
from load23_joined.solution import Solution as Joined
from long_kv_attention.solution import Solution as Original
from attention_cap288.solution import fused_attention as original_short_attention
from load23_subset.config import enabled,REQUESTS


class Solution(Attention):
    team_name='load23_subset_control'

    def generate(self,prefixes,max_new_tokens):
        self._specialization_tokens=int(max_new_tokens)
        return super().generate(prefixes,max_new_tokens)

    def _allocate(self,batch,capacity):
        active=enabled(batch,capacity,self._specialization_tokens)
        previous=getattr(self,'_load23_enabled',None)
        super()._allocate(batch,capacity)
        # A shape-compatible Graph is not reusable across a route change.
        if previous is not None and active!=previous:self._graph=None
        self._load23_enabled=active
        projection=Joined._joined_projection if active else Original._joined_projection
        self._joined_projection=projection.__get__(self,type(self))
        if (batch,capacity)==(8,288) and not active:
            self._attention_fn=original_short_attention

    @property
    def metadata(self):
        return dict(super().metadata,load23_variant='subset',workers=168,
                    authorized_requests=sorted(REQUESTS),
                    load23_enabled=getattr(self,'_load23_enabled',None),
                    numerical_acceptance='PENDING_SUBSET_FULL_GATE')
