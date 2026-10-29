#!/usr/bin/env python3
"""Small FP32 numerical checks; CPU by default, no model weights or benchmark."""
import argparse
import ast
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from attention_core.core import install_sdpa


def upstream_attention():
    # Execute the real upstream Attention and RoPE definitions without importing
    # transformers/model weights. No copied reference implementation to drift.
    source = ROOT / "progen2/models/progen/modeling_progen.py"
    tree = ast.parse(source.read_text())
    names = {"fixed_pos_embedding", "rotate_every_two", "apply_rotary_pos_emb", "ProGenAttention"}
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in names]
    namespace = dict(torch=torch, nn=nn)
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace["ProGenAttention"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=("math", "auto", "flash"), default="math")
    args = parser.parse_args()
    if args.backend == "auto":
        context = nullcontext()
    else:
        # fusion currently has Torch 2.1.2; this is an API compatibility shim
        # only for the numerical checker, with the same forced backend policy.
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            print("Numerical checker: using Torch 2.1 backend-selection API")
            context = torch.backends.cuda.sdp_kernel(
                enable_flash=args.backend == "flash", enable_math=args.backend == "math",
                enable_mem_efficient=False)
        else:
            backend = SDPBackend.MATH if args.backend == "math" else SDPBackend.FLASH_ATTENTION
            context = sdpa_kernel(backend)
    with context:
        check(args)


def check(args):
    torch.manual_seed(23)
    torch.set_num_threads(1)
    attention_type = upstream_attention()
    medium = json.loads((ROOT / "progen2/checkpoints/progen2-medium/config.json").read_text())
    # One real-width Attention module, short sequences, no full language model.
    width, heads = medium["n_embd"], medium["n_head"]
    config = SimpleNamespace(max_position_embeddings=64, attn_pdrop=0.0,
                             resid_pdrop=0.0, hidden_size=width, num_attention_heads=heads,
                             rotary_dim=medium["rotary_dim"])
    maximum_error = 0.0
    checks = 0
    for layout in ("native", "contiguous"):
        for batch in (1, 2):
            for lengths in ((8, 1, 1), (1, 1, 3), (8, 3, 1)):
                ref = attention_type(config).eval().to(args.device)
                opt = copy.deepcopy(ref)
                assert install_sdpa(opt, attention_type, layout) == 1
                assert type(opt) is type(ref)
                assert list(opt.state_dict()) == list(ref.state_dict())
                ref_past = opt_past = None
                for length in lengths:
                    hidden = torch.randn(batch, length, width, device=args.device)
                    with torch.inference_mode():
                        expected, ref_past = ref(hidden, layer_past=ref_past, use_cache=True)
                        actual, opt_past = opt(hidden, layer_past=opt_past, use_cache=True)
                    error = (actual - expected).abs().max().item()
                    maximum_error = max(maximum_error, error)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                    # Cache must be bitwise unchanged: Core never writes Q/K/V.
                    for left, right in zip(ref_past, opt_past):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    assert actual.dtype == torch.float32
                    checks += 1

    q = torch.randn(1, heads, 2, width // heads, device=args.device)
    for kwargs in (dict(attention_mask=torch.zeros(1, 1, 1, 2, device=args.device)),
                   dict(head_mask=torch.ones(1, heads, 1, 1, device=args.device))):
        try:
            opt._attn(q, q, q, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported masks must fail explicitly")
    for action, exception in (
        (lambda: opt(torch.randn(1, 2, width, device=args.device), output_attentions=True), ValueError),
        (lambda: opt._attn(q.half(), q.half(), q.half()), TypeError),
    ):
        try:
            action()
        except exception:
            pass
        else:
            raise AssertionError("Unsupported request did not fail")
    with patch("attention_core.core.F.scaled_dot_product_attention", side_effect=RuntimeError("backend unavailable")):
        try:
            opt._attn(q, q, q)
        except RuntimeError as exc:
            assert str(exc) == "backend unavailable"
        else:
            raise AssertionError("Backend failure must propagate without retry/fallback")
    print(f"PASS: {checks} tiny Attention forwards, exact KV parity; max_abs_error={maximum_error:.9g}")
    print(f"device={args.device}, backend={args.backend}; numerical check only, no performance/sequence acceptance")


if __name__ == "__main__":
    main()
