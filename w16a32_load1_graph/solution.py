"""Combination: Load2/3 W16A32 Joined/fc_out plus Load1 captured verifier Graph.

Both screened classes derive from fc_out_integration. Cooperative MRO runs
Verify -> W16 -> Integration for __init__, generate and _allocate. Load4 keeps
integration K16; Load2/3 single-step Graphs bind the W16A32 projections.
"""
from load14_verify_graph.solution import Solution as Verify
from w16a32.solution import Solution as W16


class Solution(Verify, W16):
    team_name = 'w16a32_load1_graph'

    @property
    def metadata(self):
        return dict(super().metadata, combination='w16a32-load23+load1-verify-graph',
                    numerical_acceptance='PENDING_COMBINED_FULL_TOKEN_AND_ABBA')
