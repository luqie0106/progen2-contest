#!/usr/bin/env python3
"""CPU checks for full-batch strided Attention capture and frozen-operand replay."""
import math
import unittest
from copy import deepcopy

import torch
from probe_fixed_attention import observe_matmuls, pack, probe, restore, summarize
from quant_components.core import _quantize_attention


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_attn = math.sqrt(3)
        self.bias = torch.tril(torch.ones(4, 4, dtype=torch.bool))[None, None]
        self.masked_bias = torch.tensor(-1e9)
        self.attn_dropout = torch.nn.Dropout(0.1)
        self.eval()
        _quantize_attention(self, torch.float16)


class Checks(unittest.TestCase):
    def test_strided_b8_replay_and_summary(self):
        torch.manual_seed(23)
        storage = torch.randn(8, 2, 4, 3)
        q, k, v = storage[:, :, 2:3], torch.randn_like(storage), torch.randn_like(storage)
        module = Attention()
        mask = torch.zeros(8, 1, 1, 4)
        head_mask = torch.ones(1, 2, 1, 1, dtype=torch.float16)
        with torch.inference_mode():
            recreated = restore(pack(q), "cpu")
            self.assertEqual(recreated.stride(), q.stride())
            self.assertEqual(recreated.storage_offset(), q.storage_offset())
            self.assertTrue(torch.equal(recreated, q))
            live, record = probe(module, module._attn, [q, k, v, mask, head_mask], 3, 1)
        self.assertEqual(record["inputs"][0]["shape"], [8, 2, 1, 3])
        self.assertEqual(record["inputs"][0]["stride"], list(q.stride()))
        self.assertEqual(record["effective_divisor"], math.sqrt(3))
        self.assertTrue(torch.equal(record["inputs"][3]["values"], mask))
        for operation in record["live_operations"]:
            self.assertEqual(operation["inputs"][0]["dtype"], "torch.float16")
        for operation in record["control_operations"]:
            self.assertEqual(operation["inputs"][0]["dtype"], "torch.float32")
        stats = summarize(record)
        self.assertEqual(len(stats), 6)
        self.assertEqual(stats["pipeline_fp16"]["repeats"], 3)
        changed = deepcopy(record)
        changed["stages"]["pipeline_fp16"][1][0][0, 0, 0, 0] += 0.5
        metric = summarize(changed)["pipeline_fp16"]["components"][0]
        self.assertEqual(metric["different_from_first"], 1)
        self.assertAlmostEqual(metric["max_absolute_difference_from_first"], 0.5)
        changed["stages"]["pipeline_fp16"][1][0][0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            summarize(changed)

    def test_observer_restored_on_failure(self):
        original = torch.matmul
        def fail():
            raise RuntimeError("injected failure")
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            observe_matmuls(fail)
        self.assertIs(torch.matmul, original)


if __name__ == "__main__":
    unittest.main()
