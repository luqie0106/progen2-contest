"""Replace only partial-RoPE assembly in an instance-local upstream forward."""
import ast
import inspect
import operator
import torch
import textwrap
from types import MethodType

from rope_cache.core import install_rope_cache
from rope_fp32_fused.core import FusedRopeTables


class FullHeadTables(FusedRopeTables):
    def apply_full_head(self, x, sincos, offset=0):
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

        batch, sequence, heads, width = x.shape
        rotary = sin.shape[-1]
        if rotary > width:
            raise ValueError("Rotary dimension exceeds head width")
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
        from attention_rope_layout.kernel import launch_rotary
        output, _ = launch_rotary(x, sin, cos, offset)
        return output


def transform(function, globals_copy, *, split_transform=None):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
               and ast.unparse(n.test) == 'self.rotary_dim is not None']
    if len(matches) != 1:
        raise ValueError("Expected exactly one upstream partial-RoPE block")
    node = matches[0]
    expected = ["k_rot", "k_pass", "q_rot", "q_pass", "sincos",
                "k_rot", "q_rot", "key", "query"]
    names = [n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             else None for n in node.body]
    if names != expected:
        raise ValueError("Upstream RoPE block changed; review before installation")
    # Retain sincos lookup on the rotary view, including cache identity/offset.
    node.body = [node.body[i] for i in (0, 4)] + ast.parse("""
key = apply_full_head(key, sincos, offset=offset)
query = apply_full_head(query, sincos, offset=offset)
""").body
    if split_transform is not None:
        split_transform(tree)
    ast.fix_missing_locations(tree)
    exec(compile(tree, inspect.getsourcefile(function), 'exec'), globals_copy)
    return globals_copy[function.__name__]


def install_full_head(model, attention_type, max_positions, *, split_transform=None):
    tables, count = install_rope_cache(model, attention_type, max_positions,
                                       table_type=FullHeadTables)
    for module in model.modules():
        if isinstance(module, attention_type):
            original = module.forward.__func__
            namespace = dict(original.__globals__, apply_full_head=tables.apply_full_head)
            module.forward = MethodType(transform(attention_type.forward, namespace,
                                                   split_transform=split_transform), module)
    return tables, count
