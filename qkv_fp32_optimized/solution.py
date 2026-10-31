"""Fixed grouped-QKV candidate; inherits all current integration optimizations."""
import os
from attention_rope_layout.solution import Solution as IntegratedSolution
from qkv_fp32_optimized.core import install_grouped_full_head


class Solution(IntegratedSolution):
    team_name = 'qkv_fp32_optimized_experiment'
    install_tables = staticmethod(install_grouped_full_head)

    def __init__(self, *args, **kwargs):
        if os.environ.get('PROGEN_QKV_GROUPED', '1') != '1':
            raise ValueError('This fixed candidate requires PROGEN_QKV_GROUPED=1')
        super().__init__(*args, **kwargs)

    @property
    def metadata(self):
        modules = [m for m in self.model.modules() if getattr(m, '_qkv_grouped', False)]
        return dict(super().metadata, qkv_grouped=bool(modules), grouped_modules=len(modules),
                    qkv_projection_layout='grouped-q-v-k', qkv_head_split='view',
                    description='Current FP32 integration with grouped QKV rows and view-only split')
