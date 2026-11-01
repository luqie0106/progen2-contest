#!/usr/bin/env python3
"""Strict position parity and real upstream tiny-forward checks; no weights required."""
import argparse
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from position_state_cache.core import PositionStateCache, install, transform


def upstream_forward():
    source = ROOT / 'progen2/models/progen/modeling_progen.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ProGenModel')
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    namespace = dict(torch=torch, BaseModelOutputWithPast=SimpleNamespace)
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['forward']


def pair_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
        assert torch.equal(a, b), 'Exact tensor mismatch; no tolerance is accepted'
    else:
        assert len(a) == len(b)
        for x, y in zip(a, b):
            pair_equal(x, y)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(20261101)
    rows = []
    a = PositionStateCache(1024, device, initial_capacity=4)
    other = PositionStateCache(1024, device, initial_capacity=4)
    for batch in (1, 8):
        # Includes growth, repeated hits, request reset to offset zero and long prompts.
        for offset, length in ((0, 1), (0, 32), (32, 1), (33, 1), (0, 512),
                               (512, 1), (542, 2), (0, 32), (32, 1), (1023, 1)):
            original = torch.arange(offset, offset + length, dtype=torch.long, device=device).unsqueeze(0).view(-1, length)
            actual = a.get(offset, length, device)
            pair_equal(actual, original)
            assert actual.stride() == original.stride() and actual.is_contiguous()
            pointer = a.table.data_ptr()
            again = a.get(offset, length, device)
            assert again.data_ptr() == actual.data_ptr() and pointer == a.table.data_ptr()
            rows.append(dict(batch=batch, offset=offset, length=length, shape=list(actual.shape),
                             stride=list(actual.stride()), capacity=a.table.numel(), equal=True))
    assert other.table.numel() == 4 and a.table is not other.table
    # Hits must not recreate the table. A stale early view survives later growth.
    growth = PositionStateCache(64, device, initial_capacity=4)
    early = growth.get(1, 2, device)
    growth.get(32, 1, device)
    assert torch.equal(early, torch.tensor([[1, 2]], dtype=torch.long, device=device))
    with patch('position_state_cache.core.torch.arange', side_effect=AssertionError('arange on cache hit')):
        growth.get(32, 1, device)
    for offset, length in ((1024, 1), (-1, 1), (0, 0)):
        try:
            a.get(offset, length, device)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid range accepted')
    # Meta checks allocation/migration bookkeeping only, never claims value parity there.
    migration = PositionStateCache(16, torch.device('cpu'), initial_capacity=4)
    before = migration.table
    assert migration.get(2, 3, torch.device('meta')).device.type == 'meta'
    assert before.device.type == 'cpu'  # old views/storage are not modified
    actual = migration.get(2, 3, torch.device('cpu'))
    assert torch.equal(actual, torch.tensor([[2, 3, 4]], dtype=torch.long))

    forward = upstream_forward()
    tree = ast.parse(textwrap.dedent(inspect.getsource(forward)))
    captured = []
    fix = ast.fix_missing_locations
    def capture(t):
        captured.append(copy.deepcopy(t))
        return fix(t)
    with patch('position_state_cache.core.ast.fix_missing_locations', side_effect=capture):
        patched = transform(forward, a.get)
    assert inspect.signature(patched) == inspect.signature(forward)
    for t in (tree, captured[0]):
        matches = [n for n in ast.walk(t) if isinstance(n, ast.If) and ast.unparse(n.test) == 'position_ids is None']
        assert len(matches) == 1
        matches[0].body = []
    assert ast.dump(tree) == ast.dump(captured[0]), 'AST outside position construction changed'
    # A different implementation is rejected rather than silently running uncached.
    try:
        transform(pair_equal, a.get)
    except ValueError:
        pass
    else:
        raise AssertionError('Source drift was accepted')

    # Actual upstream block + model forward; small random CPU/device tensors.
    # This is not the integrated HIP fused-RoPE/GELU model or public full generation.
    from check_rope_cache import upstream_attention
    attention, _ = upstream_attention()
    source = ROOT / 'progen2/models/progen/modeling_progen.py'
    tree = ast.parse(source.read_text())
    names = {'ProGenMLP', 'ProGenBlock'}
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    namespace = dict(torch=torch, nn=torch.nn, ProGenAttention=attention,
                     ACT2FN={'gelu_new': lambda x: 0.5*x*(1+torch.tanh((2/torch.pi)**0.5*(x+0.044715*x**3)))})
    exec(compile(tree, str(source), 'exec'), namespace)
    config = SimpleNamespace(max_position_embeddings=1024, hidden_size=64, n_embd=64, num_attention_heads=8,
                             rotary_dim=4, attn_pdrop=0., resid_pdrop=0., n_inner=None,
                             activation_function='gelu_new', layer_norm_epsilon=1e-5,
                             output_attentions=False, output_hidden_states=False, use_cache=True,
                             use_return_dict=False, n_layer=2)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.wte = torch.nn.Embedding(32, 64)
            self.h = torch.nn.ModuleList([namespace['ProGenBlock'](config) for _ in range(2)])
            self.drop = torch.nn.Identity()
            self.ln_f = torch.nn.LayerNorm(64)
            self.model_parallel = False
        def get_head_mask(self, head_mask, layers):
            return [None] * layers if head_mask is None else head_mask
        @property
        def dtype(self):
            return self.wte.weight.dtype
    Tiny.forward = forward
    original = Tiny().eval().to(device)
    candidate = copy.deepcopy(original)
    cache, provenance = install(candidate, 1024)
    assert Tiny.forward is forward and original.forward.__func__ is forward
    seen = []
    lookup = cache.get
    def observe(offset, length, device):
        value = lookup(offset, length, device)
        seen.append((offset, length, value.detach().cpu().tolist()))
        return value
    candidate.forward.__func__.__globals__['_position_state_lookup'] = observe
    model_rows = []
    with torch.inference_mode():
        for batch, prompt in ((1, 5), (8, 7), (1, 32), (8, 3)):
            pa = pb = None
            offset = 0
            for length in (prompt, 1, 1, 2):
                ids = torch.randint(0, 32, (batch, length), device=device)
                ya = original(input_ids=ids, past_key_values=pa, use_cache=True, return_dict=False)
                yb = candidate(input_ids=ids, past_key_values=pb, use_cache=True, return_dict=False)
                pair_equal(ya, yb)
                assert seen[-1][:2] == (offset, length)
                pa, pb = ya[1], yb[1]
                model_rows.append(dict(batch=batch, length=length, offset=offset, hidden_and_kv_exact=True))
                offset += length
        # Explicit positions bypass lookup; inputs_embeds and external masks retain behavior.
        n = len(seen)
        ids = torch.randint(0, 32, (8, 9), device=device)
        embeds = original.wte(ids)
        positions = torch.arange(9, device=device).view(1, 9)
        mask = torch.ones(8, 9, device=device)
        pair_equal(original(inputs_embeds=embeds, position_ids=positions, attention_mask=mask),
                   candidate(inputs_embeds=embeds, position_ids=positions, attention_mask=mask))
        assert len(seen) == n
        try:
            install(candidate, 1024)
        except ValueError:
            pass
        else:
            raise AssertionError('Double installation accepted')

    # Tiny constructor integration: the candidate inherits the existing generate unchanged.
    from qkv_fp32_optimized.solution import Solution as Parent
    from position_state_cache.solution import Solution
    from baseline.solution import Solution as Baseline
    assert Solution.generate is Parent.generate and Parent.reset is Solution.reset
    assert 'generate' not in Solution.__dict__
    def construct(self, *args, **kwargs):
        self.model = SimpleNamespace(transformer=copy.deepcopy(original))
    with patch.object(Parent, '__init__', construct), patch.object(Parent, 'metadata', property(lambda _: {})):
        solution = Solution('unused', 'unused', str(device))
        assert solution.position_cache is solution.model.transformer.position_state_cache
        assert solution.metadata['position_state_cache']
        assert solution.position_cache.table.numel() == 1024
    assert Baseline.generate.__module__ == 'baseline.solution'

    result = dict(status='passed', scope='Strict position and tiny upstream-forward checks; NOT full contest generation',
                  torch=torch.__version__, hip=torch.version.hip, device=str(device),
                  positions=rows, model_cases=model_rows, ast_outside_position_unchanged=True,
                  explicit_positions_bypass=True, constructor_inheritance_checked=True,
                  device_migration='CPU->meta->CPU allocation bookkeeping only; meta values not tested',
                  real_cross_device_migration='not tested: requires available second compute device',
                  actual_upstream_source=provenance, full_four_workload_generation='NOT_RUN')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], device=str(device), torch=torch.__version__,
                          position_cases=len(rows), tiny_forward_cases=len(model_rows),
                          full_four_workload_generation='NOT_RUN')))


if __name__ == '__main__':
    main()
