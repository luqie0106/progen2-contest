#!/usr/bin/env python3
"""Small source-class KV+RoPE integration checks; not a full-model benchmark."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import check_kv_static as checks
from kv_rope.solution import Solution, KVSolution


class Model(checks.AttentionModel):
    def modules(self):
        return iter([self.transformer.h[0].attn])


class CombinedChecks(unittest.TestCase):
    def test_actual_entry_point_generation_and_reset(self):
        dynamic, static = checks.pair()
        baseline = checks.solution(checks.BaselineSolution, dynamic)

        def init(instance, *args):
            template = checks.solution(checks.StaticSolution, static)
            template.model = Model(static)
            vars(instance).update(vars(template))

        with patch.object(KVSolution, "__init__", init):
            candidate = Solution("unused", "unused", checks.DEVICE)
        self.assertEqual(candidate.rope_cached_modules, 1)
        for prefixes, count in ((["ACDEFGHI"], 8), (["YYYY"], 3),
                                (["AAAA", "CCCC"], 5), (["ACDEFGHI"], 8), (["A" * 64], 1)):
            candidate.reset()
            self.assertEqual(candidate.generate(prefixes, count), baseline.generate(prefixes, count))
        self.assertTrue(candidate.metadata["rope_cache"])

    @torch.inference_mode()
    def test_cached_tables_and_kv_match_dynamic_attention(self):
        from rope_cache.core import install_rope_cache
        dynamic, static = checks.pair()
        model = torch.nn.Module()
        model.attention = static
        tables, count = install_rope_cache(model, type(static), 64)
        static.kv_capacity = 15
        dp = sp = None
        for length in (8, 1, 1, 3, 2):
            x = torch.randn(4, length, 128, device=checks.DEVICE)
            expected, dp = dynamic(x, layer_past=dp, use_cache=True)
            actual, sp = static(x, layer_past=sp, use_cache=True)
            torch.testing.assert_close(dp[0], sp[0], rtol=0, atol=0)
            torch.testing.assert_close(dp[1], sp[1], rtol=0, atol=0)
            # Downstream projection repeatability is checked separately by the
            # RoPE branch's boundary test; allow only its small FP32 variation.
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        inputs = [torch.randn(4, 8 if i == 0 else 1, 128, device=checks.DEVICE) for i in range(8)]
        for _ in range(2):
            past = None
            for x in inputs:
                _, past = static(x, layer_past=past, use_cache=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            past = None
            for x in inputs:
                _, past = static(x, layer_past=past, use_cache=True)
        counts = {event.key: event.count for event in profile.key_averages()}
        for name in ("aten::arange", "aten::sin", "aten::cos", "aten::new_empty"):
            self.assertEqual(counts.get(name, 0), 0, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    checks.DEVICE = args.device
    print(f"Isolated KV+RoPE integration: torch={torch.__version__}, device={args.device}")
    unittest.main(argv=[sys.argv[0]])
