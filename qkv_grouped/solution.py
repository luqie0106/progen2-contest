"""Grouped-qkv submission: the FP32 baseline with reordered projection rows.

One process measures exactly one configuration.  ``PROGEN_QKV_GROUPED=0``
installs nothing and must stay bit-identical to the FP32 baseline, which is the
control for this experiment.
"""
import os

from baseline.solution import Solution as FP32Solution
from qkv_grouped.core import install_grouped_qkv


class Solution(FP32Solution):
    team_name = "qkv_grouped_experiment"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        self.qkv_grouped = os.environ.get("PROGEN_QKV_GROUPED", "1") == "1"
        super().__init__(model_dir, tokenizer_path, device)
        self.grouped_modules = 0
        if self.qkv_grouped:
            from models.progen.modeling_progen import ProGenAttention
            self.grouped_modules = install_grouped_qkv(self.model, ProGenAttention)
        print(f"QKV grouped experiment: {self.metadata}", flush=True)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="Grouped qkv projection layout (view-only head split)",
                    qkv_grouped=self.qkv_grouped,
                    grouped_modules=self.grouped_modules)
