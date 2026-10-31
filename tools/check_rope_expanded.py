#!/usr/bin/env python3
"""CPU-executable strict expanded-table/RoPE and FP32 Math SDPA parity checks."""
import argparse
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from attention_core.core import install_sdpa
from rope_cache.core import install_rope_cache
from rope_expanded.core import ExpandedRopeTables, install_expanded_rope_cache
from check_rope_cache import upstream_attention, capture_forward


def upstream_functions():
    path = ROOT / "progen2/models/progen/modeling_progen.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                 n.name in ("rotate_every_two", "apply_rotary_pos_emb")]
    namespace = {"torch": torch}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["apply_rotary_pos_emb"]


stats = dict(comparisons=0, max_absolute_error=0., max_relative_error=0.)

def equal(a, b):
    delta = (a.double() - b.double()).abs()
    absolute = delta.max().item()
    relative = (delta / a.double().abs().clamp_min(1e-12)).max().item()
    stats["comparisons"] += 1
    stats["max_absolute_error"] = max(stats["max_absolute_error"], absolute)
    stats["max_relative_error"] = max(stats["max_relative_error"], relative)
    assert torch.equal(a, b), (a.shape, a.stride(), b.stride(), absolute, relative)
    assert a.dtype == b.dtype and a.device == b.device


def check_tables(device):
    _, fixed = upstream_attention()
    apply = upstream_functions()
    checks = 0
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for dim in (2, 4, 8, 48, 96):
            tables = ExpandedRopeTables([(dim, device)], 4)
            for batch in (1, 8):
                for length, offset in ((1, 0), (3, 0), (2, 2), (1, 8), (5, 7), (17, 1)):
                    for contiguous in (True, False):
                        base = torch.randn(batch, length, 8, dim * (1 if contiguous else 2),
                                           dtype=dtype, device=device)
                        x = base if contiguous else base[..., ::2]
                        old = fixed(x, seq_len=length + offset)
                        expanded = tables.fixed_pos_embedding(x, seq_len=length + offset)
                        for a, b in zip(old, expanded):
                            equal(a.repeat_interleave(2, -1), b)
                            assert b.dtype == torch.float32
                            assert b.stride() == (dim, 1)
                        expected = apply(x, old, offset)
                        actual = tables.apply_rotary_pos_emb(x, expanded, offset)
                        equal(expected, actual)
                        # Warm Q/K + peer layer: no rebuild/expand and shared storage.
                        with patch("rope_expanded.core._build_table", side_effect=AssertionError("rebuild")):
                            peer = tables.fixed_pos_embedding(x, seq_len=length + offset)
                            assert all(a.data_ptr() == b.data_ptr() for a, b in zip(peer, expanded))
                            equal(actual, tables.apply_rotary_pos_emb(x, peer, offset))
                        checks += 1
            probe = torch.empty(1, 1, 8, dim, dtype=dtype, device=device)
            prefix = tuple(t.clone() for t in tables.fixed_pos_embedding(probe, seq_len=18))
            grown = tables.fixed_pos_embedding(probe, seq_len=65)
            for a, b in zip(prefix, grown):
                equal(a, b[:18])
            other = ExpandedRopeTables([(dim, device)], 4)
            assert other.tables is not tables.tables
            assert other.fixed_pos_embedding(probe)[0].data_ptr() != grown[0].data_ptr()
            tables.clear()
            assert not tables.tables
            for a, b in zip(grown, tables.fixed_pos_embedding(probe, seq_len=65)):
                equal(a, b)
    # Changing default dtype must not reuse frequencies computed under another default.
    default = torch.get_default_dtype()
    tables = ExpandedRopeTables([(8, device)], 4)
    try:
        torch.set_default_dtype(torch.float64)
        x = torch.zeros(1, 4, 1, 8, device=device, dtype=torch.float32)
        for a, b in zip(fixed(x), tables.fixed_pos_embedding(x)):
            equal(a.repeat_interleave(2, -1), b)
        assert len(tables.tables) == 2
    finally:
        torch.set_default_dtype(default)
    for dim in (0, 3):
        try:
            ExpandedRopeTables([(dim, device)], 4)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid rotary dimension accepted")
    # CPU profiler only proves local operator removal, never GPU kernel savings.
    x = torch.randn(1, 1, 8, 8, device=device)
    tables = ExpandedRopeTables([(8, device)], 4)
    for name, call in (("old", lambda: apply(x, fixed(x), 0)),
                       ("expanded", lambda: tables.apply_rotary_pos_emb(x, tables.fixed_pos_embedding(x), 0))):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            call()
        repeats = sum(e.count for e in profile.key_averages() if e.key == "aten::repeat_interleave")
        assert (repeats > 0) if name == "old" else (repeats == 0)
        print(f"CPU operator check {name}: repeat_interleave_calls={repeats}")
    return checks


def check_attention(device):
    attention, _ = upstream_attention()
    count = 0
    for dim in (None, 4, 8):
        for batch in (1, 8):
            config = NS(max_position_embeddings=32, attn_pdrop=0., resid_pdrop=0.,
                        hidden_size=64, num_attention_heads=8, rotary_dim=dim)
            old = attention(config).eval().to(device)
            new = copy.deepcopy(old)
            peer = copy.deepcopy(old)
            original_state = copy.deepcopy(new.state_dict())
            install_rope_cache(old, attention, 32)
            tables, modules = install_expanded_rope_cache(nn.ModuleList([new, peer]), attention, 32)
            assert modules == 2 and len(tables.tables) == 1
            assert new.forward.__func__.__globals__["fixed_pos_embedding"].__self__ is tables
            assert peer.forward.__func__.__globals__["fixed_pos_embedding"].__self__ is tables
            for key, tensor in new.state_dict().items():
                equal(original_state[key], tensor)
            install_sdpa(old, attention)
            install_sdpa(new, attention)
            install_sdpa(peer, attention)
            # Scope wrapper must preserve cloned SDPA/RoPE forwards and outputs.
            from profile_rope_expanded import mark_forward
            peer.forward = mark_forward(peer.forward, torch.profiler.record_function)
            for steps in ((7, 1, 3), (1, 1, 2), (4,)):
                old_past = new_past = None
                for length in steps:
                    hidden = torch.randn(batch, length, 64, device=device)
                    expected = capture_forward(old, hidden, old_past)
                    actual = capture_forward(new, hidden, new_past)
                    peer_result = capture_forward(peer, hidden, old_past)
                    for stage in expected:
                        for a, b, c in zip(expected[stage], actual[stage], peer_result[stage]):
                            equal(a, b)
                            equal(a, c)
                    old_past, new_past = expected["present"], actual["present"]
                    count += 1
    return count


def check_constructor(device):
    import os
    from baseline.solution import Solution as Baseline
    from rope_expanded.solution import Solution
    attention, _ = upstream_attention()
    def fake_load(self, *_args, **_kwargs):
        self.model = nn.Module()
        self.model.transformer = nn.Module()
        block = nn.Module()
        block.attn = attention(NS(max_position_embeddings=32, attn_pdrop=0., resid_pdrop=0.,
                                 hidden_size=64, num_attention_heads=8, rotary_dim=4)).eval().to(device)
        self.model.transformer.h = nn.ModuleList([block])
    with patch.object(Baseline, "__init__", fake_load), patch.dict(sys.modules,
         {"models.progen.modeling_progen": NS(ProGenAttention=attention)}), patch.dict(os.environ,
         PROGEN_ATTENTION_BACKEND="sdpa-math", PROGEN_QKV_LAYOUT="native"):
        solution = Solution("unused", "unused", str(device))
        assert isinstance(solution.rope_tables, ExpandedRopeTables)
        assert solution.metadata["rope_expanded"]
        with patch.object(Baseline, "generate", return_value=["AC"]) as generate:
            # Local Torch 2.1 has no torch.nn.attention; context is exercised by
            # the Math context below, dispatch checked without that API here.
            solution.attention_backend = "sdpa-auto"
            assert solution.generate(["prefix"], 2) == ["AC"]
            generate.assert_called_once_with(["prefix"], 2)
        before = solution.rope_tables
        solution.reset()
        assert solution.rope_tables is before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(120)
    print(f"torch={torch.__version__}, hip={torch.version.hip}, device={device}")
    with torch.inference_mode(), torch.backends.cuda.sdp_kernel(enable_math=True, enable_flash=False,
                                                                enable_mem_efficient=False):
        cases = check_tables(device)
        forwards = check_attention(device)
        check_constructor(device)
    print(f"PASS: table/RoPE cases={cases}, FP32 Math SDPA forwards={forwards}; {stats}")
    print("torch.equal required throughout; relative denominator=max(abs(reference),1e-12).")
    print("Local tensor/Attention checks only; full-model logits, tokens and DCU remain unverified.")


if __name__ == "__main__":
    main()
