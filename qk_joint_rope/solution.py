"""Switchable candidate; the parent remains the unmodified two-launch control."""
import os
from qkv_fp32_optimized.solution import Solution as IntegratedSolution
from qkv_fp32_optimized.core import install_grouped_full_head
from qk_joint_rope.core import install_joint_grouped


class Solution(IntegratedSolution):
    team_name = 'qk_joint_rope_experiment'

    @staticmethod
    def install_tables(model, attention_type, max_positions):
        mode = os.environ.get('PROGEN_QK_JOINT_ROPE', '1')
        if mode not in ('0', '1'):
            raise ValueError('PROGEN_QK_JOINT_ROPE must be 0 or 1')
        installer = install_joint_grouped if mode == '1' else install_grouped_full_head
        return installer(model, attention_type, max_positions)

    @property
    def metadata(self):
        modules = [m for m in self.model.modules() if getattr(m, '_qk_joint_rope', False)]
        return dict(super().metadata, qk_joint_rope=bool(modules),
                    joint_rope_modules=len(modules),
                    description='Grouped FP32 integration with optional single-launch Q/K full-head RoPE')
