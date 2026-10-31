#!/usr/bin/env python3
"""CPU-only structural and numerical checks of the actual composed installers."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_rope_cache import upstream_attention
from check_attention_rope_layout import simulator
from attention_rope_layout.core import install_full_head
from attention_core.core import install_sdpa
from qkv_fp32_optimized.core import install_grouped_full_head, grouped_split
from qkv_grouped.core import group_perm


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261031)
    attention, _ = upstream_attention()
    rows = []
    # Production layout sizes, using index tensors so row order is checked exactly.
    production_layouts = []
    perm = group_perm()
    assert torch.equal(perm.sort().values, torch.arange(4608))
    for batch,length in ((1,1),(8,1),(8,32),(4,512)):
        raw = torch.arange(batch*length*4608).view(batch,length,4608)
        grouped = raw.index_select(-1,perm)
        old = raw.view(batch,length,8,576).split(192,-1)
        for role,view in enumerate(grouped.split(1536,-1)):
            head = view.view(batch,length,16,96)
            expected = old[role].reshape(batch,length,16,96)
            assert torch.equal(head,expected)
            assert head.untyped_storage().data_ptr()==grouped.untyped_storage().data_ptr()
            production_layouts.append(dict(batch=batch,length=length,role=role,
                                           shape=list(head.shape),stride=list(head.stride())))
    for batch in (1, 8):
        for rotary in (4, 8):
            cfg = SimpleNamespace(max_position_embeddings=64, attn_pdrop=0., resid_pdrop=0.,
                                  hidden_size=128, num_attention_heads=16, rotary_dim=rotary)
            a = attention(cfg).eval()
            b = copy.deepcopy(a)
            original = b.qkv_proj.weight
            weight = original.detach().clone()
            ta, ca = install_full_head(torch.nn.ModuleList([a]), attention, 64)
            tb, cb = install_grouped_full_head(torch.nn.ModuleList([b]), attention, 64)
            assert ca == cb == 1 and type(ta) is type(tb)
            assert b.qkv_proj.weight is original
            perm = group_perm(16, 8)
            assert torch.equal(perm.sort().values, torch.arange(384))
            assert torch.equal(b.qkv_proj.weight[perm.argsort()], weight)
            # Prove the generated forward differs only in the audited split segment.
            from attention_rope_layout.core import transform
            baseline_tree = []
            grouped_tree = []
            def capture(tree):
                baseline_tree.append(copy.deepcopy(tree))
                grouped_split(tree)
                grouped_tree.append(copy.deepcopy(tree))
            transform(attention.forward, dict(a.forward.__func__.__globals__), split_transform=capture)
            def remove_split(tree, end_name):
                body = tree.body[0].body
                start = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == end_name)
                end = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == 'seq_len')
                del body[start:end]
                return ast.dump(tree)
            assert remove_split(baseline_tree[0], 'mp_num') == remove_split(grouped_tree[0], '(query, value, key)')
            apply = simulator()
            for m in (a, b):
                m.forward.__func__.__globals__['apply_full_head'] = lambda x,p,offset=0: apply(x,*p,offset)[0]
                install_sdpa(torch.nn.ModuleList([m]), attention)
            pa = pb = None
            for length in (5, 1, 1, 2):
                x = torch.randn(batch, length, 128)
                with torch.inference_mode():
                    packed = b.qkv_proj(x)
                    views = [v.view(batch,length,16,8) for v in packed.split(128,-1)]
                    for v in views:
                        assert v.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
                        expected = (length*384,384,8,1)
                        assert all(size == 1 or stride == want for size,stride,want
                                   in zip(v.shape,v.stride(),expected))
                    ya, pa = a(x,layer_past=pa,use_cache=True)
                    yb, pb = b(x,layer_past=pb,use_cache=True)
                for left,right in [(ya,yb), *zip(pa,pb)]:
                    torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)
                rows.append(dict(batch=batch, length=length, rotary=rotary,
                                 qkv_strides=[list(v.stride()) for v in views],
                                 max_abs=float((ya-yb).abs().max())))
            try:
                install_grouped_full_head(torch.nn.ModuleList([b]), attention, 64)
            except RuntimeError:
                pass
            else:
                raise AssertionError('double installation accepted')
    from check_rope_fp32_fused_mlp import Checks
    from qkv_fp32_optimized.solution import Solution
    from attention_rope_layout.core import FullHeadTables
    with Checks().constructor():
        solution = Solution('unused','unused','cpu')
        info = solution.metadata
        assert isinstance(solution.rope_tables, FullHeadTables)
        assert info['grouped_modules'] == info['patched_attention_modules'] == 2
        assert info['patched_mlp_modules'] == 2
        assert all(info[k] for k in ('qkv_grouped','rope_cache','rope_expanded',
                   'rope_fp32_fused','rope_full_head_output','mlp_fusion_installed'))
        assert all('_forward' in m.forward.__func__.__kwdefaults__
                   for m in solution.model.transformer.h[0].attn.modules()
                   if type(m).__name__ == 'ProGenAttention')
    print(json.dumps(dict(status='passed', scope='CPU simulation; not HIP acceptance',
                          production_layouts=production_layouts, forward_cases=rows), indent=2))


if __name__ == '__main__':
    main()
