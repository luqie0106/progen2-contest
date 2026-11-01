"""Position-only candidate on the unchanged grouped-QKV FP32 integration."""
from qkv_fp32_optimized.solution import Solution as IntegratedSolution
from position_state_cache.core import install


class Solution(IntegratedSolution):
    team_name = 'position_state_cache_experiment'

    def __init__(self, *args, **kwargs):
        self.position_cache = None
        self.position_source = None
        super().__init__(*args, **kwargs)
        limit = int(self.model.transformer.h[0].attn.bias.shape[-1])
        self.position_cache, self.position_source = install(self.model.transformer, limit)

    @property
    def metadata(self):
        cache = self.position_cache
        return dict(super().metadata, position_state_cache=cache is not None,
                    position_cache_dtype='torch.int64',
                    position_cache_capacity=cache.table.numel() if cache is not None else None,
                    position_cache_device=str(cache.table.device) if cache is not None else None,
                    position_cache_scope='model instance; immutable integer values; no request cursor',
                    position_source=self.position_source)
