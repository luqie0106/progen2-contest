"""Instance-local, input-independent RoPE tables for ProGen Attention."""
from types import FunctionType, MethodType

import torch


def _build_table(dim, max_positions, device):
    """Build a table with the same operation order as upstream fixed_pos_embedding."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2) / dim))
    sinusoid_inp = torch.einsum(
        "i , j -> i j", torch.arange(max_positions), inv_freq
    ).to(device).float()
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


class RopeTables:
    def __init__(self, dimensions_and_devices, max_positions):
        self.max_positions = int(max_positions)
        self.tables = {}
        for dim, device in dimensions_and_devices:
            key = (int(dim), torch.device(device))
            if key not in self.tables:
                self.tables[key] = _build_table(key[0], self.max_positions, key[1])

    def fixed_pos_embedding(self, x, seq_dim=1, seq_len=None):
        dim = x.shape[-1]
        if seq_len is None:
            seq_len = x.shape[seq_dim]
        key = (dim, x.device)
        if key not in self.tables:
            raise ValueError(f"No precomputed RoPE table for dimension/device {key}")
        if seq_len > self.max_positions:
            raise ValueError(
                f"RoPE sequence length {seq_len} exceeds precomputed limit {self.max_positions}"
            )
        sin, cos = self.tables[key]
        return sin[:seq_len], cos[:seq_len]

    @property
    def table_bytes(self):
        return sum(t.numel() * t.element_size() for pair in self.tables.values() for t in pair)


def install_rope_cache(model, attention_type, max_positions, *, table_type=RopeTables):
    """Bind cached table lookup into each unwrapped upstream Attention forward."""
    modules = [module for module in model.modules() if isinstance(module, attention_type)]
    if not modules:
        raise RuntimeError("No ProGenAttention modules found; RoPE cache was not installed")

    originals = []
    dimensions_and_devices = []
    for module in modules:
        forward = module.forward
        if not isinstance(forward, MethodType) or forward.__self__ is not module:
            raise TypeError("RoPE cache requires the unwrapped upstream ProGenAttention.forward")
        function = forward.__func__
        if function is not attention_type.forward:
            fixed = function.__globals__.get("fixed_pos_embedding")
            if isinstance(getattr(fixed, "__self__", None), RopeTables):
                raise TypeError("RoPE cache is already installed on this Attention module")
            raise TypeError("RoPE cache must be installed before Attention wrappers such as SDPA")
        dim = module.rotary_dim if module.rotary_dim is not None else module.head_dim
        dimensions_and_devices.append((dim, module.qkv_proj.weight.device))
        originals.append((module, function))

    tables = table_type(dimensions_and_devices, max_positions)
    for module, function in originals:
        globals_copy = dict(function.__globals__)
        globals_copy["fixed_pos_embedding"] = tables.fixed_pos_embedding
        if hasattr(tables, "apply_rotary_pos_emb"):
            globals_copy["apply_rotary_pos_emb"] = tables.apply_rotary_pos_emb
        patched = FunctionType(
            function.__code__, globals_copy, function.__name__,
            function.__defaults__, function.__closure__,
        )
        patched.__kwdefaults__ = function.__kwdefaults__
        patched.__annotations__ = dict(function.__annotations__)
        patched.__dict__.update(function.__dict__)
        patched.__module__ = function.__module__
        patched.__qualname__ = function.__qualname__
        module.forward = MethodType(patched, module)

    return tables, len(modules)
