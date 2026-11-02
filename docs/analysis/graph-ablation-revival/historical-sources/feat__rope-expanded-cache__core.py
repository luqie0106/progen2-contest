"""Model-owned expanded FP32 RoPE tables; no input-dependent or global cache."""
import torch
from rope_cache.core import RopeTables, _build_table, install_rope_cache


class ExpandedRopeTables(RopeTables):
    def __init__(self, dimensions_and_devices, max_positions):
        self.max_positions = int(max_positions)
        self.tables = {}
        for dim, device in dimensions_and_devices:
            self._get(int(dim), torch.device(device), torch.float32, self.max_positions)

    def _get(self, dim, device, input_dtype, length):
        if dim <= 0 or dim % 2:
            raise ValueError("RoPE requires a positive even effective rotary dimension")
        # Upstream always emits FP32 tables, even for FP16/BF16 Q/K. Keep that
        # promotion; never cast tables to input_dtype. Default dtype affects the
        # CPU frequency calculation, so it is also part of the cache identity.
        key = (dim, device, input_dtype, torch.get_default_dtype())
        pair = self.tables.get(key)
        if pair is None or pair[0].shape[0] < length:
            capacity = max(length, self.max_positions,
                           2 * pair[0].shape[0] if pair is not None else 0)
            with torch.no_grad():
                fresh = tuple(t.repeat_interleave(2, dim=-1)
                              for t in _build_table(dim, capacity, device))
                if pair is not None:
                    # Growth cannot replace values already consumed, even if a
                    # backend chooses a different sin/cos kernel for a new size.
                    for old, new in zip(pair, fresh):
                        new[:old.shape[0]].copy_(old)
            self.tables[key] = pair = fresh
        return pair

    def fixed_pos_embedding(self, x, seq_dim=1, seq_len=None):
        length = x.shape[seq_dim] if seq_len is None else seq_len
        sin, cos = self._get(x.shape[-1], x.device, x.dtype, length)
        return sin[:length], cos[:length]

    def apply_rotary_pos_emb(self, x, sincos, offset=0):
        sin, cos = (t[None, offset:offset + x.shape[1], None, :] for t in sincos)
        # Exact upstream rotate_every_two, then the original two mul + add.
        x1 = x[:, :, :, ::2]
        x2 = x[:, :, :, 1::2]
        rotated = torch.stack((-x2, x1), axis=-1).flatten(-2)
        return (x * cos) + (rotated * sin)

    def clear(self):
        """Release retained device tables after an explicit model migration."""
        self.tables.clear()


def install_expanded_rope_cache(model, attention_type, max_positions):
    return install_rope_cache(model, attention_type, max_positions,
                              table_type=ExpandedRopeTables)
