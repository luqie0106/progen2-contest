"""FP32 RoPE cache followed by the existing SDPA Attention implementation."""
from contextlib import nullcontext
import json
import os

from attention_core.core import install_sdpa
from rope_cache.solution import Solution as RopeSolution


class Solution(RopeSolution):
    team_name = "rope_sdpa_fp32_experiment"
    default_attention_backend = "sdpa-auto"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        self.attention_backend = os.environ.get("PROGEN_ATTENTION_BACKEND", self.default_attention_backend)
        self.qkv_layout = os.environ.get("PROGEN_QKV_LAYOUT", "native")
        if self.attention_backend not in ("sdpa-auto", "sdpa-math", "sdpa-flash"):
            raise ValueError(f"Unknown SDPA backend: {self.attention_backend}")
        if self.qkv_layout not in ("native", "contiguous"):
            raise ValueError(f"Unknown QKV layout: {self.qkv_layout}")
        # RopeSolution prepares tables and binds the original forward first.
        # SDPA then wraps that bound forward and replaces only its _attn core.
        super().__init__(model_dir, tokenizer_path, device)
        from models.progen.modeling_progen import ProGenAttention
        self.attention_modules = install_sdpa(self.model, ProGenAttention, self.qkv_layout)
        print("ROPE_SDPA_METADATA=" + json.dumps(self.metadata, sort_keys=True), flush=True)

    @property
    def metadata(self):
        return dict(super().metadata,
                    description="FP32 RoPE cache and SDPA Attention",
                    attention_backend=self.attention_backend,
                    qkv_layout=self.qkv_layout,
                    patched_attention_modules=self.attention_modules)

    def generate(self, prefixes, max_new_tokens):
        context = nullcontext()
        if self.attention_backend in ("sdpa-math", "sdpa-flash"):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backend = (SDPBackend.MATH if self.attention_backend == "sdpa-math"
                       else SDPBackend.FLASH_ATTENTION)
            context = sdpa_kernel(backend)
        with context:
            return super().generate(prefixes, max_new_tokens)
