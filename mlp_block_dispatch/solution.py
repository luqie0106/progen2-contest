"""Isolated block-dispatch MLP candidate on the joint-QK control."""
from qk_joint_rope.solution import Solution as Control


class Solution(Control):
    team_name = 'mlp_block_dispatch_experiment'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.metadata['qk_joint_rope']:
            raise ValueError('This experiment requires the joint-QK control')
        from mlp_native.runtime import load_native
        from mlp_block_dispatch.core import install
        self.mlp_dispatch_blocks = install(self.model, load_native())

    @property
    def metadata(self):
        return dict(super().metadata,
                    mlp_block_dispatch=getattr(self, 'mlp_dispatch_blocks', 0),
                    mlp_dispatch_precision='fp32', mlp_dispatch_solutions='frozen-decode-M1-M4-M8')
