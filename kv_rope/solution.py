"""FP32 static KV storage/views combined with the original RoPE table cache."""
from pathlib import Path
import sys

# The KV entry point imports its model package from its submission directory.
KV_ROOT = Path(__file__).resolve().parents[1] / "submission" / "kv_static"
if str(KV_ROOT) not in sys.path:
    sys.path.append(str(KV_ROOT))

from submission.kv_static.solution import Solution as KVSolution
from rope_cache.core import install_rope_cache


class Solution(KVSolution):
    team_name = "kv_rope_fp32_experiment"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        super().__init__(model_dir, tokenizer_path, device)
        attention = self.model.transformer.h[0].attn
        self.rope_tables, self.rope_cached_modules = install_rope_cache(
            self.model, type(attention), int(attention.bias.shape[-1])
        )

    @property
    def metadata(self):
        return dict(super().metadata,
                    team_name=self.team_name,
                    description="FP32 static KV storage/views and cached RoPE tables",
                    rope_cache=True, rope_cached_modules=self.rope_cached_modules,
                    rope_table_bytes=self.rope_tables.table_bytes)
