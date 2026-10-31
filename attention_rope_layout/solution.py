"""Isolated full-head RoPE output on the validated FP32 integration."""
from rope_fp32_fused_mlp.solution import Solution as IntegratedSolution
from attention_rope_layout.core import install_full_head


class Solution(IntegratedSolution):
    team_name = "attention_rope_layout_experiment"
    install_tables = staticmethod(install_full_head)

    @property
    def metadata(self):
        return dict(super().metadata, rope_full_head_output=True,
                    description="FP32 integration with full-head RoPE output; no post-RoPE cat")
