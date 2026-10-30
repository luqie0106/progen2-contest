"""Isolated Attention Core submission, reusing the unchanged FP32 baseline API."""
from contextlib import nullcontext
import os

from baseline.solution import Solution as FP32Solution
from attention_core.core import install_sdpa


class Solution(FP32Solution):
    team_name = "attention_core_fp32_experiment"

    def __init__(self, model_dir, tokenizer_path, device="cuda:0"):
        self.attention_backend = os.environ.get("PROGEN_ATTENTION_BACKEND", "sdpa-auto")
        self.qkv_layout = os.environ.get("PROGEN_QKV_LAYOUT", "native")
        self.attention_dtype = os.environ.get("PROGEN_ATTN_DTYPE", "fp32")
        if self.attention_backend not in ("original", "sdpa-auto", "sdpa-math", "sdpa-flash"):
            raise ValueError(f"Unknown Attention backend: {self.attention_backend}")
        if self.qkv_layout not in ("native", "contiguous"):
            raise ValueError(f"Unknown QKV layout: {self.qkv_layout}")
        if self.attention_dtype not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"Unknown Attention core dtype: {self.attention_dtype}")
        if self.attention_backend == "original" and self.qkv_layout != "native":
            raise ValueError("original control requires native layout")
        if self.attention_backend == "original" and self.attention_dtype != "fp32":
            raise ValueError("original control requires fp32 attention dtype")
        super().__init__(model_dir, tokenizer_path, device)
        from models.progen.modeling_progen import ProGenAttention
        self.attention_modules = 0
        if self.attention_backend != "original":
            self.attention_modules = install_sdpa(self.model, ProGenAttention, self.qkv_layout,
                                                 self.attention_dtype)
        print(f"Attention experiment: {self.metadata}", flush=True)

    @property
    def metadata(self):
        return dict(super().metadata, description="Isolated Attention Core experiment",
                    attention_backend=self.attention_backend, qkv_layout=self.qkv_layout,
                    attention_dtype=self.attention_dtype,
                    patched_attention_modules=self.attention_modules)

    def generate(self, prefixes, max_new_tokens):
        # One context per request rather than toggling backend flags per layer/token.
        context = nullcontext()
        if self.attention_backend in ("sdpa-math", "sdpa-flash"):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backend = (SDPBackend.MATH if self.attention_backend == "sdpa-math"
                       else SDPBackend.FLASH_ATTENTION)
            context = sdpa_kernel(backend)
        with context:
            return super().generate(prefixes, max_new_tokens)
