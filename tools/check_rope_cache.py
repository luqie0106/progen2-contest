#!/usr/bin/env python3
"""Check RoPE table parity and ProGen Attention output/KV parity without weights."""
import argparse
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from rope_cache.core import RopeTables, _build_table, install_rope_cache


def upstream_attention():
    source = ROOT / "progen2/models/progen/modeling_progen.py"
    tree = ast.parse(source.read_text())
    names = {"fixed_pos_embedding", "rotate_every_two", "apply_rotary_pos_emb", "ProGenAttention"}
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in names]
    namespace = {"torch": torch, "nn": nn}
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace["ProGenAttention"], namespace["fixed_pos_embedding"]


def assert_pair_equal(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert torch.equal(a, b), f"tensor mismatch: max_abs={(a - b).abs().max().item()}"


def check_table_parity(fixed, device):
    for dim in (48, 96):
        tables = RopeTables([(dim, device)], 1024)
        for length in (1, 32, 512, 1024):
            sample = torch.empty(2, length, 16, dim, device=device)
            actual = tables.fixed_pos_embedding(sample, seq_dim=1, seq_len=length)
            expected = fixed(sample, seq_dim=1, seq_len=length)
            assert_pair_equal(actual, expected)
        # Offset slicing in apply_rotary_pos_emb must see the same table rows.
        sample = torch.randn(1, 3, 4, dim, device=device)
        sincos_cached = tables.fixed_pos_embedding(sample, seq_len=12)
        sincos_reference = fixed(sample, seq_len=12)
        namespace = {"torch": torch, "nn": nn}
        source = ROOT / "progen2/models/progen/modeling_progen.py"
        tree = ast.parse(source.read_text())
        rope_names = {"rotate_every_two", "apply_rotary_pos_emb"}
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in rope_names]
        exec(compile(tree, str(source), "exec"), namespace)
        apply_rotary = namespace["apply_rotary_pos_emb"]
        assert_pair_equal((apply_rotary(sample, sincos_cached, offset=9),),
                          (apply_rotary(sample, sincos_reference, offset=9),))
        try:
            tables.fixed_pos_embedding(sample, seq_len=1025)
        except ValueError:
            pass
        else:
            raise AssertionError("table lookup must reject lengths beyond its precomputed limit")


def check_attention(attention_type, original_fixed, device, width, heads, rotary_dim, batch):
    max_positions = 1024
    config = SimpleNamespace(max_position_embeddings=max_positions, attn_pdrop=0.0,
                             resid_pdrop=0.0, hidden_size=width,
                             num_attention_heads=heads, rotary_dim=rotary_dim)
    torch.manual_seed(71 + width + (rotary_dim or 0))
    reference = attention_type(config).eval().to(device)
    optimized = copy.deepcopy(reference)
    optimized_peer = copy.deepcopy(reference)
    before = copy.deepcopy(optimized.state_dict())
    # Multiple Attention layers must use one table for the shared dimension/device.
    with patch("rope_cache.core._build_table", wraps=_build_table) as build_table:
        tables, count = install_rope_cache(nn.ModuleList([optimized, optimized_peer]),
                                           attention_type, max_positions)
        assert build_table.call_count == 1
    assert count == 2
    assert len(tables.tables) == 1
    assert list(reference.state_dict()) == list(optimized.state_dict())
    for key, value in before.items():
        assert torch.equal(value, optimized.state_dict()[key])
    assert type(optimized) is type(reference)
    assert optimized.forward.__func__.__globals__["fixed_pos_embedding"].__self__ is tables
    assert optimized_peer.forward.__func__.__globals__["fixed_pos_embedding"].__self__ is tables
    assert reference.forward.__func__.__globals__["fixed_pos_embedding"] is original_fixed
    installed_forward = optimized.forward.__func__
    try:
        install_rope_cache(nn.ModuleList([optimized]), attention_type, max_positions)
    except TypeError as exc:
        assert "already installed" in str(exc)
    else:
        raise AssertionError("reinstalling RoPE cache must fail explicitly")
    assert optimized.forward.__func__ is installed_forward

    wrapped = copy.deepcopy(reference)

    def wrapper(self, *args, **kwargs):
        return reference(*args, **kwargs)

    wrapped.forward = type(reference.forward)(wrapper, wrapped)
    try:
        install_rope_cache(nn.ModuleList([wrapped]), attention_type, max_positions)
    except TypeError as exc:
        assert "unwrapped upstream" in str(exc) or "before Attention wrappers" in str(exc)
    else:
        raise AssertionError("installing after an Attention wrapper must fail explicitly")

    # Prove no table construction is attempted in any prefill/decode/chunk call.
    with patch("rope_cache.core._build_table", side_effect=AssertionError("unexpected rebuild")):
        for lengths in ((8, 1, 3), (5, 2)):
            reference_past = optimized_past = None
            for length in lengths:
                hidden = torch.randn(batch, length, width, device=device)
                with torch.inference_mode():
                    expected, reference_past = reference(hidden, layer_past=reference_past,
                                                         use_cache=True)
                    actual, optimized_past = optimized(hidden, layer_past=optimized_past,
                                                       use_cache=True)
                assert_pair_equal((expected,), (actual,))
                assert_pair_equal(reference_past, optimized_past)
            # A fresh request starts from no previous KV state; cached tables remain safe to reuse.
            fresh = torch.randn(batch, 4, width, device=device)
            with torch.inference_mode():
                expected, expected_past = reference(fresh, use_cache=True)
                actual, actual_past = optimized(fresh, use_cache=True)
            assert_pair_equal((expected,), (actual,))
            assert_pair_equal(expected_past, actual_past)

    # An unrelated upstream Attention remains bound to the original global function.
    probe = torch.empty(1, 2, 1, rotary_dim or (width // heads), device=device)
    assert_pair_equal(original_fixed(probe, seq_len=2),
                      reference.forward.__func__.__globals__["fixed_pos_embedding"](
                          probe, seq_len=2))
    return tables.table_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device is unavailable: {device}")

    torch.set_num_threads(1)
    attention_type, original_fixed = upstream_attention()
    check_table_parity(original_fixed, device)
    medium_bytes = check_attention(attention_type, original_fixed, device,
                                   width=1536, heads=16, rotary_dim=48, batch=1)
    full_head_bytes = check_attention(attention_type, original_fixed, device,
                                      width=64, heads=8, rotary_dim=None, batch=2)
    print("PASS: RoPE sin/cos tables match upstream bitwise through position 1023.")
    print("PASS: prefill, token decode, cached chunks, fresh requests, and KV tensors match bitwise.")
    print(f"device={device}; medium-table-bytes={medium_bytes}; full-head-table-bytes={full_head_bytes}")
    print("Numerical check only; no full model, DCU acceptance, or performance claim.")


if __name__ == "__main__":
    main()
