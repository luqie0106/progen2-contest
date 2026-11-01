"""Replace only the upstream integer position construction on one model instance."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import MethodType

import torch


class PositionStateCache:
    """Read-only integer values, no request cursor or input-dependent state.

    Growth/device changes replace the one retained table. Existing views remain
    valid; callers must not mutate them. Production preallocates the context limit.
    """

    def __init__(self, limit, device, *, initial_capacity=None):
        self.limit = int(limit)
        capacity = self.limit if initial_capacity is None else int(initial_capacity)
        if not 0 < capacity <= self.limit:
            raise ValueError('Position capacity must be in [1, context limit]')
        self.table = torch.arange(capacity, dtype=torch.long, device=device)

    def get(self, offset, length, device):
        end = offset + length
        if offset < 0 or length <= 0 or end > self.limit:
            raise ValueError('Position range exceeds model context')
        capacity = self.table.numel()
        if end > capacity or self.table.device != device:
            capacity = min(self.limit, max(end, 2 * capacity)) if end > capacity else capacity
            self.table = torch.arange(capacity, dtype=torch.long, device=device)
        # Slice the 1-D table BEFORE view: preserve upstream [length, 1] stride,
        # including its singleton row. There is no floating point computation.
        return self.table[offset:end].view(1, length)


def transform(function, lookup):
    """Fail on source drift; every AST node except the audited block is retained."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
               and ast.unparse(n.test) == 'position_ids is None']
    expected = ast.parse('''
position_ids = torch.arange(past_length, input_shape[-1] + past_length, dtype=torch.long, device=device)
position_ids = position_ids.unsqueeze(0).view(-1, input_shape[-1])
''').body
    if len(matches) != 1 or [ast.dump(n) for n in matches[0].body] != [ast.dump(n) for n in expected]:
        raise ValueError('Upstream position construction changed; review before installing')
    matches[0].body = ast.parse('position_ids = _position_state_lookup(past_length, input_shape[-1], device)').body
    ast.fix_missing_locations(tree)
    namespace = dict(function.__globals__, _position_state_lookup=lookup)
    exec(compile(tree, inspect.getsourcefile(function), 'exec'), namespace)
    return namespace[function.__name__]


def install(transformer, limit):
    if hasattr(transformer, 'position_state_cache'):
        raise ValueError('Position cache already installed')
    original = transformer.forward.__func__
    cache = PositionStateCache(limit, transformer.wte.weight.device)
    patched = transform(original, cache.get)
    source = Path(inspect.getsourcefile(original)).resolve()
    transformer.forward = MethodType(patched, transformer)
    transformer.position_state_cache = cache
    return cache, dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       function=original.__qualname__)
