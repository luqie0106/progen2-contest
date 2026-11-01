"""Install only a paired RoPE call after the existing grouped-QKV installation."""
import ast
import inspect
import operator
import textwrap
from types import MethodType
import torch
from attention_rope_layout.core import transform as full_head_transform
from qkv_fp32_optimized.core import grouped_split, install_grouped_full_head


def validate(query, key, sincos, offset):
    if len(sincos) != 2:
        raise ValueError('Expected shared sin/cos pair')
    sin, cos = sincos
    if query.ndim != 4 or key.ndim != 4 or sin.ndim != 2 or cos.ndim != 2:
        raise ValueError('Expected Q/K [B,S,H,D] and rank-2 sin/cos')
    if any(t.dtype != torch.float32 for t in (query, key, sin, cos)):
        raise TypeError('Joint RoPE requires FP32 throughout')
    if any(t.device != key.device for t in (query, sin, cos)):
        raise ValueError('Q/K and tables must share a device')
    if any(t.requires_grad for t in (query, key, sin, cos)) and torch.is_grad_enabled():
        raise RuntimeError('Joint RoPE does not support autograd')
    if query.shape[:2] != key.shape[:2] or min(*query.shape, *key.shape) <= 0:
        raise ValueError('Q/K must share nonempty batch and sequence dimensions')
    rotary = sin.shape[1]
    if rotary <= 0 or rotary % 2 or rotary > min(query.shape[3], key.shape[3]):
        raise ValueError('Rotary width must be positive, even and within both heads')
    if cos.shape[1] != rotary or any(s < 0 for t in (query, key, sin, cos) for s in t.stride()):
        raise ValueError('Invalid table width or negative stride')
    offset = operator.index(offset)
    if offset < 0 or any(t.shape[0] < offset + key.shape[1] for t in (sin, cos)):
        raise ValueError('Shared offset/sequence exceeds sin/cos tables')
    return offset


def apply_joint(query, key, sincos, offset=0):
    offset = validate(query, key, sincos, offset)
    if key.device.type != 'cuda' or torch.version.hip is None:
        raise RuntimeError('Joint RoPE requires real HIP')
    from qk_joint_rope.kernel import launch_joint
    return launch_joint(query, key, *sincos, offset)[0]


def joint_forward(function, namespace):
    # Reuse existing upstream-drift and grouped-split validation first.
    full_head_transform(function, namespace, split_transform=grouped_split)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'self.rotary_dim is not None')
    node.body = [node.body[i] for i in (0, 4)] + ast.parse(
        'query, key = apply_joint(query, key, sincos, offset=offset)').body
    grouped_split(tree)
    ast.fix_missing_locations(tree)
    exec(compile(tree, inspect.getsourcefile(function), 'exec'), namespace)
    return namespace[function.__name__]


def install_joint_grouped(model, attention_type, max_positions):
    tables, count = install_grouped_full_head(model, attention_type, max_positions)
    for module in model.modules():
        if isinstance(module, attention_type):
            namespace = dict(module.forward.__func__.__globals__, apply_joint=apply_joint)
            module.forward = MethodType(joint_forward(attention_type.forward, namespace), module)
            module._qk_joint_rope = True
    return tables, count
