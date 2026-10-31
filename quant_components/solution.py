"""Isolated per-component mixed-precision submission on the unchanged FP32 baseline.

Scope and dtype are read once at construction, so one process measures exactly one
configuration. ``PROGEN_QUANT_SCOPE=none`` performs no modification at all and must
stay bit-identical to the FP32 baseline.
"""
import os

from baseline.solution import Solution as FP32Solution
from quant_components.core import DTYPES, SCOPES, install_quantization


class Solution(FP32Solution):
    team_name = "quant_components_experiment"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        self.quant_scope = os.environ.get("PROGEN_QUANT_SCOPE", "none")
        self.quant_dtype = os.environ.get("PROGEN_QUANT_DTYPE", "fp16")
        if self.quant_scope not in SCOPES:
            raise ValueError(f"Unknown quant scope: {self.quant_scope} (expected one of {SCOPES})")
        if self.quant_dtype not in DTYPES:
            raise ValueError(f"Unknown quant dtype: {self.quant_dtype} (expected one of {tuple(DTYPES)})")
        super().__init__(model_dir, tokenizer_path, device)
        self.quantized_modules = 0
        if self.quant_scope != "none":
            from models.progen.modeling_progen import ProGenAttention, ProGenMLP
            self.quantized_modules = install_quantization(
                self.model, self.quant_scope, self.quant_dtype, ProGenAttention, ProGenMLP)
        print(f"Quant experiment: {self.metadata}", flush=True)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="Component-isolated mixed-precision experiment",
                    quant_scope=self.quant_scope,
                    quant_dtype=self.quant_dtype,
                    quantized_modules=self.quantized_modules)
