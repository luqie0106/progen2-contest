#!/usr/bin/env python3
"""CPU integration checks for full-batch, all-layer boundary tracing."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import torch
from check_precision_diagnostics import toy
from diagnose_precision import ROOT, capture, write_json
from trace_precision_boundaries import build_summary, compare_fields, trace_once
from repeat_precision_point import digest


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = torch.nn.Linear(4, 12)
        self.out_proj = torch.nn.Linear(4, 4)
        self.scale_attn = 2.0
        self.bias = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        self.masked_bias = torch.tensor(-1e9)

    def _attn(self, q, k, v, attention_mask=None, head_mask=None):
        weights = (q @ k.transpose(-1,-2) / self.scale_attn).softmax(-1)
        return weights @ v, weights

    def forward(self, hidden):
        q, k, v = [x[:, None] for x in self.qkv_proj(hidden).chunk(3, -1)]
        output, _ = self._attn(q, k, v)
        return self.out_proj(output[:, 0])


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = torch.nn.LayerNorm(4)
        self.attn = Attention()
        self.mlp = torch.nn.Linear(4, 4)

    def forward(self, x):
        z = self.ln_1(x)
        return (self.attn(z) + self.mlp(z) + x,)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.Module()
        self.transformer.h = torch.nn.ModuleList([Block(), Block()])
        self.transformer.ln_f = torch.nn.LayerNorm(4)
        self.lm_head = torch.nn.Linear(4, 22)

    def forward(self, input_ids, past_key_values=None, **kwargs):
        x = torch.nn.functional.one_hot(input_ids % 4, 4).float()
        for block in self.transformer.h:
            x = block(x)[0]
        return SimpleNamespace(logits=self.lm_head(self.transformer.ln_f(x)), past_key_values=1)


class Checks(unittest.TestCase):
    def test_all_layers_full_batch_and_changed_boundary(self):
        torch.manual_seed(23)
        solution = toy()
        solution.model = Model().eval()
        load = {"prefixes": ["AC"]*8}
        reference = capture(solution, load["prefixes"], 3)
        first = trace_once(solution, reference, load, 2)
        second = trace_once(solution, reference, load, 2)
        self.assertEqual(len(first["attention_state"]), 2)
        self.assertEqual(first["fields"]["layer_00/query"]["shape"][0], 8)
        self.assertFalse(any(r["different_values"] for r in compare_fields(first["fields"], second["fields"])))
        with torch.inference_mode():
            second["fields"]["layer_01/query"]["values"][0,0,0,0] += 0.125
        changes = [r for r in compare_fields(first["fields"], second["fields"]) if r["different_values"]]
        self.assertEqual([r["boundary"] for r in changes], ["layer_01/query"])
        self.assertAlmostEqual(changes[0]["max_absolute_difference"], 0.125)
        self.assertTrue(torch.equal(second["generation"]["tokens"], reference["tokens"][:2]))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            run = Path(directory)
            torch.save({"toy": {"free": reference}}, run / "reference_capture.pt")
            config = {"source_config": {"reference_sha256": digest(run / "reference_capture.pt"),
                      "position": 2, "sample": 0, "pair": ["A", "C"], "load": {"id": "toy", "batch_size": 8}},
                      "repeats": 2, "load_layers": {}, "layer_counts": {}}
            for role in ("control", "candidate"):
                torch.save(first, run / f"{role}_001.pt")
                torch.save(second, run / f"{role}_002.pt")
                config["load_layers"][role] = list(first["fields"])
                config["layer_counts"][role] = 2
            write_json(run / "config.json", config)
            summary = build_summary(run)
            self.assertEqual(len(summary), 4)
            self.assertIsNone(summary[0]["first_changed_boundary"])
            self.assertEqual(summary[1]["first_changed_boundary"], "layer_01/query")
            self.assertEqual(summary[1]["attention_state_changes"], [])
            config["source_config"]["reference_sha256"] = "bad"
            write_json(run / "config.json", config)
            with self.assertRaisesRegex(ValueError, "Reference hash mismatch"):
                build_summary(run)
        self.assertFalse(solution.model._forward_hooks)
        self.assertFalse(solution.model._forward_pre_hooks)
        for block in solution.model.transformer.h:
            self.assertEqual(block.attn._attn.__func__, Attention._attn)

    def test_cleanup_after_capture_failure(self):
        solution = toy()
        solution.model = Model().eval()
        reference = capture(solution, ["AC"]*8, 3)
        def fail(*args):
            raise RuntimeError("injected")
        solution.model.transformer.h[1].attn._attn = fail
        with self.assertRaisesRegex(RuntimeError, "injected"):
            trace_once(solution, reference, {"prefixes": ["AC"]*8}, 2)
        self.assertFalse(solution.model._forward_pre_hooks)
        self.assertFalse(solution.model.transformer.h[0]._forward_hooks)
        self.assertIs(solution.model.transformer.h[1].attn._attn, fail)


if __name__ == "__main__":
    unittest.main()
