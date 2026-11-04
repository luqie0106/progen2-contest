"""New fc_out full-model candidate; never changes the model's prefill modules."""
from load23_subset.solution import Solution as Subset
from fc_out_full.fc_callable import FixedFCOut


class Solution(Subset):
    team_name='fc_out_splitk4_load23_full'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._original_fc_out=tuple(p['fc_out'] for p in self._joined_parts)
        self._fixed_fc_out=tuple(FixedFCOut(b.mlp.fc_out.weight,b.mlp.fc_out.bias) for b in self.blocks)
        self._fc_out_enabled=None

    def _allocate(self,batch,capacity):
        super()._allocate(batch,capacity)
        active=self._load23_enabled
        if active!=self._fc_out_enabled:
            methods=self._fixed_fc_out if active else self._original_fc_out
            for parts,fn in zip(self._joined_parts,methods):parts['fc_out']=fn
            self._fc_out_enabled=active

    @property
    def metadata(self):
        return dict(super().metadata,load23_variant='fc_out_full',
                    fc_out_enabled=getattr(self,'_fc_out_enabled',None),
                    numerical_acceptance='PENDING_NEW_FULL_TOKEN_AND_PERFORMANCE_GATES')
