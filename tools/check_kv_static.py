#!/usr/bin/env python3
"""Isolated source-class checks, not full-model accuracy or DCU performance.

Uses actual repository Attention/Solution definitions via AST so local checks
need torch but not the server's legacy Transformers installation or weights.
"""
import argparse
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Sequence
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cpu"


def source_class(path, name):
    tree = ast.parse(path.read_text())
    names = {name, "fixed_pos_embedding", "rotate_every_two", "apply_rotary_pos_emb"}
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    namespace = {"torch": torch, "nn": torch.nn, "Sequence": Sequence,
                 "AMINO_ACIDS": "ACDEFGHIKLMNPQRSTVWY"}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace[name]


Dynamic = source_class(ROOT / "progen2/models/progen/modeling_progen.py", "ProGenAttention")
Static = source_class(ROOT / "submission/kv_static/kv_static_model/modeling_progen.py", "ProGenAttention")
BaselineSolution = source_class(ROOT / "baseline/solution.py", "Solution")
StaticSolution = source_class(ROOT / "submission/kv_static/solution.py", "Solution")


def pair():
    config = SimpleNamespace(max_position_embeddings=64, hidden_size=128,
                             num_attention_heads=8, attn_pdrop=0., resid_pdrop=0., rotary_dim=8)
    torch.manual_seed(123)
    dynamic, static = Dynamic(config).to(DEVICE).eval(), Static(config).to(DEVICE).eval()
    static.load_state_dict(dynamic.state_dict())
    return dynamic, static


class Tokenizer:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"

    def encode(self, text):
        return SimpleNamespace(ids=[self.alphabet.index(char) for char in text])

    def id_to_token(self, token):
        return self.alphabet[token]


class AttentionModel:
    """Tiny deterministic adapter exercising the real Solution.generate loop."""
    def __init__(self, attention):
        self.config = SimpleNamespace(max_position_embeddings=64)
        self.transformer = SimpleNamespace(h=[SimpleNamespace(attn=attention)])
        generator = torch.Generator().manual_seed(456)
        self.embedding = torch.randn(20, 128, generator=generator).to(DEVICE)
        self.head = torch.randn(128, 20, generator=generator).to(DEVICE)

    def __call__(self, input_ids, past_key_values, use_cache, **kwargs):
        past = None if past_key_values is None else past_key_values[0]
        hidden, present = self.transformer.h[0].attn(
            self.embedding[input_ids], layer_past=past, use_cache=use_cache)
        return SimpleNamespace(logits=hidden @ self.head,
                               past_key_values=(present,) if use_cache else None)


def solution(cls, attention):
    result = cls.__new__(cls)
    result.torch = torch
    result.device = torch.device(DEVICE)
    result.tokenizer = Tokenizer()
    result.allowed_ids = torch.arange(20, device=DEVICE)
    result.model = AttentionModel(attention)
    return result


class KVChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_attention_prefill_decode_and_chunks(self):
        for batch, chunks in ((1, [8, 1, 1, 1]), (4, [8, 1, 3, 2]), (8, [1, 1, 1]), (1, [60, 4])):
            with self.subTest(batch=batch, chunks=chunks):
                dynamic, static = pair()
                static.kv_capacity = sum(chunks)
                dp = sp = None
                for length in chunks:
                    x = torch.randn(batch, length, 128, device=DEVICE)
                    a, dp = dynamic(x, layer_past=dp, use_cache=True)
                    b, sp = static(x, layer_past=sp, use_cache=True)
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    for reference, actual in zip(dp, sp):
                        torch.testing.assert_close(reference, actual, rtol=0, atol=0)

    def test_generate_reuse_reset_shapes_and_no_stale_history(self):
        dynamic, static = pair()
        baseline, candidate = solution(BaselineSolution, dynamic), solution(StaticSolution, static)
        # Same allocation, different prefix and shorter valid history; then grow,
        # change batch, and repeat an earlier request without reset in between.
        cases = [(["ACDEFGHI"], 8), (["YYYY"], 3), (["ACDEFGHI"], 8),
                 (["GGGGGGGG"], 16), (["AAAA", "CCCC"], 5), (["ACDEFGHI"], 8)]
        pointers = []
        for index, (prefixes, tokens) in enumerate(cases):
            if index == 1:
                candidate.reset()
                self.assertEqual(static.kv_capacity, 0)
                with torch.inference_mode():
                    static.kv_key_buffer.fill_(float("nan"))
                    static.kv_value_buffer.fill_(float("nan"))
            expected = baseline.generate(prefixes, tokens)
            self.assertEqual(candidate.generate(prefixes, tokens), expected)
            pointers.append(static.kv_key_buffer.data_ptr())
        self.assertEqual(pointers[0], pointers[1])
        self.assertEqual(pointers[0], pointers[2])
        self.assertEqual(static.kv_key_buffer.shape[0], 1)

    def test_single_token_needs_no_cache_and_context_limit(self):
        dynamic, static = pair()
        baseline, candidate = solution(BaselineSolution, dynamic), solution(StaticSolution, static)
        self.assertEqual(candidate.generate(["A" * 64], 1), baseline.generate(["A" * 64], 1))
        self.assertIsNone(static.kv_key_buffer)
        with self.assertRaises(ValueError):
            candidate.generate(["A" * 64], 2)

    @torch.inference_mode()
    def test_cache_reallocates_after_dtype_change(self):
        _, static = pair()
        static.kv_capacity = 12
        static(torch.randn(1, 8, 128, device=DEVICE), use_cache=True)
        # Plain cache storage is deliberately not a model weight/buffer. A new
        # prefill must replace it when the model's dtype changes.
        static.double()
        x = torch.randn(1, 8, 128, device=DEVICE, dtype=torch.float64)
        output, past = static(x, use_cache=True)
        self.assertEqual(past[0].dtype, torch.float64)
        self.assertEqual(past[1].dtype, torch.float64)
        self.assertTrue(all(view.dtype == torch.float64
                            for views in static.kv_views.values() for view in views))
        self.assertTrue(torch.isfinite(output).all())

    @torch.inference_mode()
    def test_warm_cache_needs_no_allocations_or_history_cat(self):
        dynamic, static = pair()
        static.kv_capacity = 15
        inputs = [torch.randn(1, 8 if step == 0 else 1, 128, device=DEVICE) for step in range(8)]
        past = None
        for x in inputs:
            _, past = static(x, layer_past=past, use_cache=True)
        pointer = static.kv_key_buffer.data_ptr()
        views_before = {position: tuple(id(view) for view in views)
                        for position, views in static.kv_views.items()}
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            past = None
            for x in inputs:
                _, past = static(x, layer_past=past, use_cache=True)
        counts = {event.key: event.count for event in profile.key_averages()}
        self.assertEqual(counts.get("aten::new_empty", 0), 0)
        # Four cats per step remain in the unchanged RoPE path, none append history.
        self.assertEqual(counts["aten::cat"], 32)
        # Compare on this Torch build rather than hard-coding version-specific
        # dispatcher counts. KV views must not add multi-axis slices.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as baseline_profile:
            past = None
            for x in inputs:
                _, past = dynamic(x, layer_past=past, use_cache=True)
        baseline_counts = {event.key: event.count for event in baseline_profile.key_averages()}
        self.assertLessEqual(counts["aten::slice"], baseline_counts["aten::slice"])
        self.assertLessEqual(counts["aten::as_strided"], baseline_counts["aten::as_strided"])
        self.assertEqual(static.kv_key_buffer.data_ptr(), pointer)
        self.assertEqual(views_before, {position: tuple(id(view) for view in views)
                                       for position, views in static.kv_views.items()})
        print("Isolated warm Attention ATen counts:", {key: counts.get(key, 0) for key in
              ("aten::slice", "aten::as_strided", "aten::narrow", "aten::copy_", "aten::cat", "aten::new_empty")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu for local checks; cuda:0 for server checks")
    args = parser.parse_args()
    DEVICE = args.device
    print(f"Isolated source-class checks: torch={torch.__version__}, device={DEVICE}; not a benchmark")
    unittest.main(argv=[sys.argv[0]])
