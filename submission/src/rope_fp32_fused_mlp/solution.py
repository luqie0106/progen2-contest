"""Keep the fused-RoPE runtime and replace only ProGenMLP activations."""
import json
import os

from rope_fp32_fused.solution import Solution as FusedRopeSolution


class Solution(FusedRopeSolution):
    team_name = "rope_fp32_fused_mlp_experiment"
    default_attention_backend = "sdpa-math"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        required = {"PROGEN_ATTENTION_BACKEND": "sdpa-math",
                    "PROGEN_QKV_LAYOUT": "native",
                    "PROGEN_MLP_VARIANT": "custom-gelu",
                    "PROGEN_MLP_DTYPE": "float32"}
        for key, value in required.items():
            if os.environ.get(key, value) != value:
                raise ValueError(f"This composition requires {key}={value}")
        # Parent initialization reads metadata before the GELU installation.
        self.patched_mlp_modules = 0
        super().__init__(model_dir, tokenizer_path, device)
        from mlp_fusion.gelu import FusedNewGELU
        modules = [m for m in self.model.modules() if type(m).__name__ == "ProGenMLP"]
        if not modules:
            raise ValueError("No ProGenMLP found")
        for module in modules:
            module.act = FusedNewGELU(module.act).eval()
        self.patched_mlp_modules = len(modules)
        print("ROPE_FP32_FUSED_MLP_METADATA=" + json.dumps(self.metadata, sort_keys=True), flush=True)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="FP32 Math SDPA, expanded fused RoPE and custom GELU",
                    mlp_variant="custom-gelu", mlp_dtype="float32",
                    patched_mlp_modules=self.patched_mlp_modules,
                    mlp_fusion_installed=self.patched_mlp_modules > 0,
                    compile_enabled=False, kv_cache_optimization=False,
                    numerical_acceptance="requires_combined_dcu_validation")
