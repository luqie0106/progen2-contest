"""FP32, inference-only SDPA experiment; no changes to RoPE or KV storage."""
from types import MethodType

import torch
from torch.nn import functional as F


def install_sdpa(model, attention_type, layout="native"):
    """Replace only _attn on existing modules, preserving module names/types.

    Extra masks/attention-weight outputs are deliberately rejected: the upstream
    finite -1e9 replacement is not identical to SDPA's -inf in degenerate rows.
    The competition generation path uses neither feature.
    """
    if layout not in ("native", "contiguous"):
        raise ValueError(f"Unknown QKV layout: {layout}")
    count = 0
    for module in model.modules():
        if not isinstance(module, attention_type):
            continue
        scale = 1.0 / float(module.scale_attn)

        def core(self, query, key, value, attention_mask=None, head_mask=None,
                 *, _scale=scale):
            if self.training or attention_mask is not None or head_mask is not None:
                raise ValueError("SDPA experiment requires eval mode and no external/head mask")
            if any(x.dtype != torch.float32 for x in (query, key, value)):
                raise TypeError("SDPA experiment requires FP32 Q/K/V")
            q_len, k_len = query.size(-2), key.size(-2)
            if not 0 < q_len <= k_len <= self.bias.size(-1):
                raise ValueError("Attention lengths exceed the upstream causal-mask domain")
            # Square prefill: upper-left and bottom-right triangles coincide.
            # One-token decode: all cached keys are visible (no mask allocation).
            # Cached chunks: retain the exact bottom-right causal-buffer slice.
            mask = None
            causal = q_len == k_len and q_len > 1
            if 1 < q_len < k_len:
                mask = self.bias[:, :, k_len - q_len:k_len, :k_len]
            if layout == "contiguous":
                query, key, value = (x.contiguous() for x in (query, key, value))
            output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=0.0,
                is_causal=causal, scale=_scale,
            )
            return output, None

        original_forward = module.forward

        def forward(self, hidden_states, attention_mask=None, layer_past=None,
                    head_mask=None, use_cache=False, output_attentions=False,
                    *, _forward=original_forward):
            if output_attentions:
                raise ValueError("SDPA experiment does not return attention weights")
            return _forward(hidden_states, attention_mask, layer_past, head_mask,
                            use_cache, output_attentions)

        module._attn = MethodType(core, module)
        module.forward = MethodType(forward, module)
        count += 1
    if not count:
        raise RuntimeError("No ProGenAttention modules found; SDPA was not installed")
    return count
