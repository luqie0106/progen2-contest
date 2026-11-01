#!/usr/bin/env python3
"""CPU execution of actual kernel AST, or explicit HIP bitwise checks."""
import argparse
import ast
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from check_rope_fp32_fused import Pointer, CPULanguage, cases
from check_rope_cache import upstream_attention, capture_forward, assert_pair_equal
from rope_expanded.core import ExpandedRopeTables, install_expanded_rope_cache
from attention_rope_layout.core import FullHeadTables, install_full_head
from attention_core.core import install_sdpa
from rope_fusion_artifacts import save_compiled


def simulator():
    path = ROOT / 'attention_rope_layout/kernel.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_rotary_kernel')
    function.decorator_list = []
    assert next(a for a in function.args.args if a.arg == 'OFFSET').annotation is None
    language = CPULanguage()
    namespace = {'tl': language}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    def apply(x, sin, cos, offset):
        out = torch.empty(x.shape, dtype=torch.float32)
        for program in range((x.numel() + 255) // 256):
            language.program = program
            namespace['_rotary_kernel'](Pointer(x), Pointer(sin), Pointer(cos), Pointer(out),
                *x.stride(), *sin.stride(), *cos.stride(), *x.shape[:3], sin.shape[-1], x.shape[-1], offset, 256)
        return out, None
    return apply


def check_forward(apply):
    attention, _ = upstream_attention()
    count = 0
    for batch in (1, 8):
        for rotary in (4, 8):
            config = SimpleNamespace(max_position_embeddings=32, attn_pdrop=0., resid_pdrop=0.,
                hidden_size=64, num_attention_heads=8, rotary_dim=rotary)
            ref = attention(config).eval()
            cand = copy.deepcopy(ref)
            install_expanded_rope_cache(torch.nn.ModuleList([ref]), attention, 32)
            install_full_head(torch.nn.ModuleList([cand]), attention, 32)
            cand.forward.__func__.__globals__['apply_full_head'] = lambda x,pair,offset=0: apply(x,*pair,offset)[0]
            install_sdpa(torch.nn.ModuleList([ref]), attention)
            install_sdpa(torch.nn.ModuleList([cand]), attention)
            past_ref = past_cand = None
            with torch.inference_mode():
                for length in (3, 1, 1, 2):
                    hidden = torch.randn(batch, length, 64)
                    a = capture_forward(ref, hidden, past_ref)
                    b = capture_forward(cand, hidden, past_cand)
                    for key in a:
                        assert_pair_equal(a[key], b[key], key)
                    past_ref, past_cand = a['present'], b['present']
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--artifacts', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(739)
    if args.device == 'cpu':
        apply = simulator()
    else:
        assert torch.version.hip and args.artifacts, 'HIP checks require --artifacts'
        from attention_rope_layout.kernel import launch_rotary
        apply = launch_rotary
        args.artifacts.mkdir(parents=True, exist_ok=False)
    count = 0
    for name, rotated_view, pair, offset in cases(args.device):
        r = rotated_view.shape[-1]
        # Construct full heads with QKV-like strides and a nonzero storage offset.
        b,s,h,_ = rotated_view.shape
        width = 96 if r == 48 else (r if count % 2 else r+5)
        packed = torch.randn(b,s,h,3*width,device=args.device)
        x = packed[...,width:2*width]
        x[...,:r].copy_(rotated_view)
        if width > r:
            x[...,-1] = -0.0
        expected = torch.cat((ExpandedRopeTables.apply_rotary_pos_emb(None,x[...,:r],pair,offset),x[...,r:]),-1)
        actual, compiled = apply(x,*pair,offset)
        assert torch.equal(actual.view(torch.int32),expected.view(torch.int32)), name
        assert actual.stride() == expected.stride(), name
        if compiled is not None:
            save_compiled(compiled,args.artifacts/name)
        count += 1
    forwards = check_forward(simulator())
    print(json.dumps(dict(device=args.device,kernel_cases=count,forward_cases=forwards,
        status='passed',scope='CPU simulation only' if args.device=='cpu' else 'HIP tensors and CPU forward simulation')))


if __name__ == '__main__':
    main()
