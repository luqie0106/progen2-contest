#!/usr/bin/env python3
"""Strict RoPE/Attention boundary parity; report downstream projection differences separately."""
import argparse
import ast
import copy
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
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


def assert_pair_equal(left, right, label="tensor"):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert torch.equal(a, b), (f"{label} mismatch: shape={tuple(a.shape)}, "
                                   f"max_abs={(a - b).abs().max().item()}")


def capture_forward(module, hidden, past):
    values = {}
    handles = []
    def qkv_hook(_module, _args, result):
        values['qkv'] = (result.detach().clone(),)
    def output_pre_hook(_module, args):
        values['out_proj_input'] = (args[0].detach().clone(),)
    handles.append(module.qkv_proj.register_forward_hook(qkv_hook))
    handles.append(module.out_proj.register_forward_pre_hook(output_pre_hook))
    original_attn = module._attn
    had_instance_attn = '_attn' in module.__dict__
    saved_instance_attn = module.__dict__.get('_attn')
    def attn(self, query, key, value, *args, **kwargs):
        values['rotated_query_key_value'] = tuple(t.detach().clone() for t in (query, key, value))
        result = original_attn(query, key, value, *args, **kwargs)
        values['attention_output'] = (result[0].detach().clone(),)
        return result
    module._attn = MethodType(attn, module)
    try:
        with torch.inference_mode():
            output, present = module(hidden, layer_past=past, use_cache=True)
        values['final_output'] = (output,)
        values['present'] = present
    finally:
        for handle in handles:
            handle.remove()
        if had_instance_attn:
            module._attn = saved_instance_attn
        else:
            del module._attn
    return values


def diagnose_forward(reference, optimized, hidden, past, tables, original_fixed):
    """Explicit failure diagnostic; preserve the strict assertion and model math."""
    length = hidden.shape[1] + (past[0].shape[-2] if past is not None else 0)
    dim = reference.rotary_dim or reference.head_dim
    sample = hidden.new_empty(1, hidden.shape[1], reference.num_attention_heads, dim)
    cached = tables.fixed_pos_embedding(sample, seq_len=length)
    fresh = original_fixed(sample, seq_len=length)
    print(f"DIAGNOSTIC seq_len={length}, rotary_dim={dim}", flush=True)

    def compare(label, left, right):
        for index, (a, b) in enumerate(zip(left, right)):
            print(f"  {label}[{index}]: equal={torch.equal(a, b)}, "
                  f"max_abs={(a-b).abs().max().item():.9g}, "
                  f"shape={tuple(a.shape)}, strides={a.stride()}/{b.stride()}", flush=True)

    compare("cached/fresh sincos", cached, fresh)

    # Three explicitly requested diagnostic executions, with identical inputs/KV.
    # Compare baseline to itself before attributing a difference to the cache.
    first = capture_forward(reference, hidden, past)
    repeat = capture_forward(reference, hidden, past)
    cached_run = capture_forward(optimized, hidden, past)
    for name in first:
        compare(f"baseline repeat {name}", first[name], repeat[name])
        compare(f"baseline/cache {name}", first[name], cached_run[name])


def check_table_parity(fixed, device):
    for dim in (48, 96):
        tables = RopeTables([(dim, device)], 1024)
        for length in (1, 5, 7, 8, 9, 12, 32, 512, 1024):
            sample = torch.empty(2, length, 16, dim, device=device)
            actual = tables.fixed_pos_embedding(sample, seq_dim=1, seq_len=length)
            expected = fixed(sample, seq_dim=1, seq_len=length)
            assert_pair_equal(actual, expected, f"sincos dim={dim} length={length}")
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


def check_attention(attention_type, original_fixed, device, width, heads, rotary_dim, batch,
                    diagnose=False, strict_output=False):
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

    output_differences = []

    def compare_call(hidden, reference_past, optimized_past, label):
        previous_reference_past = reference_past
        expected = capture_forward(reference, hidden, reference_past)
        actual = capture_forward(optimized, hidden, optimized_past)
        # The server showed a non-bitwise-repeatable output projection even for
        # baseline vs itself. Gate the unchanged inputs to that operation, not
        # its independently executed final result. No tolerance is introduced.
        try:
            for name in ('qkv', 'rotated_query_key_value', 'attention_output',
                         'out_proj_input', 'present'):
                assert_pair_equal(expected[name], actual[name], label + ' ' + name)
            for tensor in expected['final_output'] + actual['final_output']:
                assert tensor.dtype == hidden.dtype and torch.isfinite(tensor).all(), label
            error = (expected['final_output'][0] - actual['final_output'][0]).abs().max().item()
            output_differences.append(error)
            if strict_output:
                assert_pair_equal(expected['final_output'], actual['final_output'], label + ' final_output')
        except AssertionError:
            print(f"FAIL: {label}", flush=True)
            if diagnose:
                diagnose_forward(reference, optimized, hidden, previous_reference_past,
                                 tables, original_fixed)
            raise
        return expected['present'], actual['present']

    # These instrumented calls are numerical checks, never timing evidence.
    with patch("rope_cache.core._build_table", side_effect=AssertionError("unexpected rebuild")):
        for lengths in ((8, 1, 3), (5, 2)):
            reference_past = optimized_past = None
            for length in lengths:
                hidden = torch.randn(batch, length, width, device=device)
                label = f"width={width} batch={batch} steps={lengths} current={length}"
                reference_past, optimized_past = compare_call(
                    hidden, reference_past, optimized_past, label)
            fresh = torch.randn(batch, 4, width, device=device)
            compare_call(fresh, None, None, f"width={width} fresh request")

    print(f"Projection report width={width}: differing_calls="
          f"{sum(error != 0 for error in output_differences)}/{len(output_differences)}, "
          f"max_abs={max(output_differences):.9g}; final-output bitwise parity "
          f"{'required' if strict_output else 'reported, not certified'}", flush=True)

    # An unrelated upstream Attention remains bound to the original global function.
    probe = torch.empty(1, 2, 1, rotary_dim or (width // heads), device=device)
    assert_pair_equal(original_fixed(probe, seq_len=2),
                      reference.forward.__func__.__globals__["fixed_pos_embedding"](
                          probe, seq_len=2))
    return tables.table_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--diagnose", action="store_true",
                        help="On failure, compare intermediate tensors and baseline repeatability; still fail")
    parser.add_argument("--strict-output", action="store_true",
                        help="Also require final projection output bitwise equality (may fail baseline repeatability on HIP)")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device is unavailable: {device}")

    print(f"torch={torch.__version__}, hip={torch.version.hip}, device={device}, "
          f"default_dtype={torch.get_default_dtype()}, "
          f"matmul_precision={torch.get_float32_matmul_precision()}, "
          f"matmul_allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    torch.set_num_threads(1)
    attention_type, original_fixed = upstream_attention()
    check_table_parity(original_fixed, device)
    print("PASS: standalone table/offset checks (including all Attention test lengths).", flush=True)
    medium_bytes = check_attention(attention_type, original_fixed, device,
                                   width=1536, heads=16, rotary_dim=48, batch=1,
                                   diagnose=args.diagnose, strict_output=args.strict_output)
    full_head_bytes = check_attention(attention_type, original_fixed, device,
                                      width=64, heads=8, rotary_dim=None, batch=2,
                                      diagnose=args.diagnose, strict_output=args.strict_output)
    print("PASS: RoPE sin/cos tables match upstream bitwise through position 1023.")
    print("PASS: QKV, rotated Q/K/V, Attention output, projection input and KV match bitwise "
          "for prefill, decode, cached chunks and fresh requests.")
    print(f"device={device}; medium-table-bytes={medium_bytes}; full-head-table-bytes={full_head_bytes}")
    print("Boundary check only; final projected output parity is reported separately. "
          "Full-model generation consistency and performance still require Benchmark.")


if __name__ == "__main__":
    main()
