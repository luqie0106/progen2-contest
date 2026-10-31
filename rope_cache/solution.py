"""FP32 baseline generation with instance-local cached RoPE tables."""
from baseline.solution import Solution as FP32Solution
from rope_cache.core import install_rope_cache


class Solution(FP32Solution):
    team_name = "rope_cache_fp32_experiment"
    install_tables = staticmethod(install_rope_cache)

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        super().__init__(model_dir, tokenizer_path, device)
        from models.progen.modeling_progen import ProGenAttention

        attention = self.model.transformer.h[0].attn
        max_positions = int(attention.bias.shape[-1])
        self.rope_tables, self.rope_cached_modules = self.install_tables(
            self.model, ProGenAttention, max_positions
        )

    @property
    def metadata(self):
        data = dict(super().metadata)
        data.update(
            team_name=self.team_name,
            description="FP32 baseline with input-independent cached RoPE tables",
            rope_cache=True,
            rope_cached_modules=self.rope_cached_modules,
            rope_max_positions=self.rope_tables.max_positions,
            rope_table_count=len(self.rope_tables.tables),
            rope_table_bytes=self.rope_tables.table_bytes,
            rope_prepared_in_init=True,
            precision="fp32",
        )
        return data
