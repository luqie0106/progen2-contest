"""Latest FP32 integration plus the fixed B4/L512 prefill candidate."""
from long_kv_attention.solution import Solution as Integration
from full_prefill_compile.candidate import install


class Solution(Integration):
    team_name = 'long_kv_prefill_experiment'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill_experiment = install(self.blocks)
        self.prefill_experiment['enabled'] = True
