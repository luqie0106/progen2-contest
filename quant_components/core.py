"""Component-isolated mixed-precision experiment on top of the FP32 baseline.

Three mutually exclusive scopes, each quantizing exactly one part of the block so
their gains can be added up and attributed:

    attn    the QK^T / softmax / AV math inside ``_attn``; no projection
    linear  the attention projections ``qkv_proj`` and ``out_proj``
    mlp     ``fc_in`` and ``fc_out``; GELU stays FP32 between them

``lm_head`` is deliberately never quantized: it has ~0.006% of the parameters,
is the last op before the argmax, and the probe measured no speedup for it.

Two rules keep the comparison honest:

* Every quantized module returns FP32, so the KV cache and every downstream layer
  stay FP32. Only the chosen matmuls change dtype.
* ``attn`` reimplements the upstream pipeline exactly -- same matmul, same scale,
  same mask, same softmax order -- and changes only the operand dtype. It does
  not switch to ``scaled_dot_product_attention``, because that would change the
  implementation as well as the precision and destroy the attribution.
"""
from types import MethodType

import torch


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
SCOPES = ("none", "attn", "linear", "mlp")


def _mark_quantized(module, dtype):
    module._quant_dtype = dtype


def _quantize_linear(module, dtype):
    """Hold the weight in ``dtype`` and cast the activation in and out.

    Replacing the parameter keeps the memory saving real instead of leaving an
    unused FP32 copy behind. The output cast returns the FP32 contract to every
    caller, including the KV cache.
    """
    if getattr(module, "_quant_dtype", None) is not None:
        raise RuntimeError("module was already quantized")
    module.weight.data = module.weight.data.to(dtype)
    if module.bias is not None:
        module.bias.data = module.bias.data.to(dtype)
    _mark_quantized(module, dtype)
    inner = module.forward

    def forward(self, x, *, _inner=inner, _dtype=dtype):
        if x.dtype == _dtype:
            return _inner(x)
        return _inner(x.to(_dtype)).to(torch.float32)

    module.forward = MethodType(forward, module)
    return 1


def _quantize_attention(module, dtype):
    """Same pipeline as the upstream ``_attn``, only the matmul operands change.

    Upstream upcasts Q/K to FP32 and keeps softmax in FP32. This version runs the
    two matmuls in ``dtype`` and keeps the scale, mask, softmax and the FP32
    return exactly as upstream, so the only difference is matmul precision.
    """
    if getattr(module, "_quant_dtype", None) is not None:
        raise RuntimeError("attention module was already quantized")
    # Upstream divides the scores by sqrt(head_dim); keep the divisor itself.
    # (The SDPA experiment stored the reciprocal because SDPA takes a multiplier.)
    divisor = float(module.scale_attn)
    _mark_quantized(module, dtype)

    def attn(self, query, key, value, attention_mask=None, head_mask=None,
             *, _divisor=divisor, _dtype=dtype):
        q_len, k_len = query.size(-2), key.size(-2)
        causal_mask = self.bias[:, :, k_len - q_len:k_len, :k_len]

        # Only the QK^T operands are reduced; the product is accumulated and
        # handled in FP32 afterwards so the softmax path matches upstream.
        weights = torch.matmul(query.to(_dtype), key.to(_dtype).transpose(-1, -2))
        weights = weights.to(torch.float32)
        weights = weights / _divisor
        weights = torch.where(causal_mask, weights, self.masked_bias.to(weights.dtype))
        if attention_mask is not None:
            weights = weights + attention_mask
        weights = torch.nn.Softmax(dim=-1)(weights)
        weights = weights.to(_dtype)
        weights = self.attn_dropout(weights)
        if head_mask is not None:
            weights = weights * head_mask
        output = torch.matmul(weights, value.to(_dtype))
        return output.to(torch.float32), weights

    module._attn = MethodType(attn, module)
    return 1


def install_quantization(model, scope, dtype_name, attention_type, mlp_type):
    """Quantize one scope; returns the number of modified modules."""
    if scope not in SCOPES:
        raise ValueError(f"Unknown quant scope: {scope}")
    if dtype_name not in DTYPES:
        raise ValueError(f"Unknown quant dtype: {dtype_name}")
    if scope == "none":
        return 0

    dtype = DTYPES[dtype_name]
    count = 0
    for module in model.modules():
        if scope == "attn" and isinstance(module, attention_type):
            count += _quantize_attention(module, dtype)
        elif scope == "linear" and isinstance(module, attention_type):
            count += _quantize_linear(module.qkv_proj, dtype)
            count += _quantize_linear(module.out_proj, dtype)
        elif scope == "mlp" and isinstance(module, mlp_type):
            count += _quantize_linear(module.fc_in, dtype)
            count += _quantize_linear(module.fc_out, dtype)
    if not count:
        raise RuntimeError(f"No modules matched scope {scope}; nothing was quantized")
    return count
