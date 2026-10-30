"""RoPE pre-expanded cache followed by unchanged FP32 SDPA."""
from rope_sdpa.solution import Solution as RopeSDPASolution
from rope_expanded.core import install_expanded_rope_cache


class Solution(RopeSDPASolution):
    team_name = "rope_expanded_sdpa_fp32_experiment"
    install_tables = staticmethod(install_expanded_rope_cache)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="Pre-expanded FP32 RoPE cache and unchanged SDPA",
                    rope_expanded=True,
                    rope_table_format="position,effective_rotary_dim",
                    rope_growth="geometric; preserve existing prefix",
                    rope_lifecycle="model instance; clear explicitly after migration")
