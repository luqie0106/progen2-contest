"""Compose the two unchanged candidate methods through their original classes."""
from load23_attention.solution import Solution as Attention
from load23_joined.solution import Solution as Joined


class Solution(Attention, Joined):
    team_name = 'load23_attention_joined_combination'

    @property
    def metadata(self):
        return dict(super().metadata, load23_variant='combined',
                    numerical_acceptance='PENDING_COMBINED_FULL_TOKEN_GATE')
