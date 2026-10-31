"""Independent FP32 fused-RoPE experiment on the expanded-table baseline."""
from rope_expanded.solution import Solution as ExpandedSolution
from rope_fp32_fused.core import install_fused_rope_cache


class Solution(ExpandedSolution):
    team_name = "rope_fp32_fused_experiment"
    install_tables = staticmethod(install_fused_rope_cache)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="FP32 expanded RoPE tables with fused rotation",
                    rope_fp32_fused=True,
                    rope_kernel="triton_hip_single_launch",
                    rope_fusion_options={
                        "enable_fp_fusion": False,
                        "allow_flush_denorm": False,
                        "reorder_instr": 0,
                        "num_warps": 4,
                        "num_stages": 1,
                    })
