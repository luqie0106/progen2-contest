"""Model-owned FP32 RoPE tables with a fused HIP Triton application."""
import operator

import torch

from rope_cache.core import install_rope_cache
from rope_expanded.core import ExpandedRopeTables


class FusedRopeTables(ExpandedRopeTables):
    """Expanded tables using an independent fused FP32 rotation kernel."""

    def apply_rotary_pos_emb(self, x, sincos, offset=0):
        if x.ndim != 4:
            raise ValueError("Fused RoPE input must have shape [batch, sequence, heads, rotary]")
        if x.dtype != torch.float32:
            raise TypeError(f"Fused RoPE supports FP32 input, got {x.dtype}")
        if x.device.type != "cuda" or torch.version.hip is None:
            raise RuntimeError("Fused RoPE requires a HIP PyTorch cuda device")
        if x.requires_grad and torch.is_grad_enabled():
            raise RuntimeError("Fused RoPE does not support autograd")
        if len(sincos) != 2:
            raise ValueError("sincos must contain exactly (sin, cos)")
        sin, cos = sincos
        if sin.ndim != 2 or cos.ndim != 2:
            raise ValueError("RoPE sin and cos tables must be rank-2")
        if any(t.dtype != torch.float32 for t in (sin, cos)):
            raise TypeError("Fused RoPE tables must be FP32")
        if any(t.device != x.device for t in (sin, cos)):
            raise ValueError("Fused RoPE input and tables must share a device")
        if (sin.requires_grad or cos.requires_grad) and torch.is_grad_enabled():
            raise RuntimeError("Fused RoPE does not support autograd")

        batch, sequence, heads, rotary = x.shape
        if min(batch, sequence, heads) <= 0 or rotary <= 0 or rotary % 2:
            raise ValueError("Fused RoPE requires nonempty dimensions and a positive even rotary size")
        if any(stride < 0 for tensor in (x, sin, cos) for stride in tensor.stride()):
            raise ValueError("Negative strides are not supported")
        offset = operator.index(offset)
        if offset < 0:
            raise ValueError("RoPE offset must be nonnegative")
        if any(table.shape[0] < offset + sequence or table.shape[1] != rotary
               for table in (sin, cos)):
            raise ValueError("RoPE table does not cover the requested positions and rotary size")

        # Tensor pointers supplied to Triton already reference each view's first
        # element; storage_offset must not be added again.
        from rope_fp32_fused.kernel import launch_rotary
        output, _ = launch_rotary(x, sin, cos, offset)
        return output


def install_fused_rope_cache(model, attention_type, max_positions):
    return install_rope_cache(model, attention_type, max_positions,
                              table_type=FusedRopeTables)
