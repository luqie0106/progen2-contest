#!/usr/bin/env python3
"""CPU integration checks for frozen actual MLP inputs and independent stage replays."""
import unittest
import torch
from probe_fixed_mlp import parameters, replay, run_stages, summary, value_hash
from probe_fixed_attention import pack


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_in = torch.nn.Linear(4, 16)
        self.act = torch.nn.GELU(approximate="tanh")
        self.fc_out = torch.nn.Linear(16, 4)
        self.dropout = torch.nn.Dropout(0.1)
        self.eval()

    def forward(self, x):
        return self.dropout(self.fc_out(self.act(self.fc_in(x))))


class Checks(unittest.TestCase):
    def test_full_batch_fixed_pipeline_and_operators(self):
        torch.manual_seed(23)
        model = MLP()
        x = torch.randn(8, 3, 4)[:, 1:2]
        before = parameters(model)
        with torch.inference_mode():
            _, live = run_stages(model, x)
            snapshot = {"input": pack(x), "live": live}
            result = replay(model, snapshot, 3, 1)
        stats = summary(snapshot, result)
        self.assertIsNone(stats["first_varying_pipeline_boundary"])
        self.assertEqual(result["replay_input_layout"]["shape"][0], 8)
        self.assertEqual(result["replay_input_layout"]["stride"], list(x.stride()))
        self.assertEqual(result["replay_input_layout"]["storage_offset"], x.storage_offset())
        self.assertEqual({n:p["sha256"] for n,p in before.items()}, {n:p["sha256"] for n,p in parameters(model).items()})
        with torch.inference_mode():
            result["pipeline"][1]["fc_in"]["values"][0,0,0] += 0.5
        self.assertEqual(summary(snapshot, result)["first_varying_pipeline_boundary"], "fc_in")
        self.assertEqual(stats["fixed_operators"]["gelu"]["different_from_first"], 0)
        self.assertFalse(model.fc_in._forward_hooks)
        self.assertFalse(model.fc_out._forward_pre_hooks)
        self.assertEqual(value_hash(x), value_hash(x.contiguous()))

    def test_hook_cleanup_on_error(self):
        model = MLP()
        def fail(x):
            raise RuntimeError("injected")
        model.act.forward = fail
        with self.assertRaisesRegex(RuntimeError, "injected"):
            run_stages(model, torch.zeros(8, 1, 4))
        self.assertFalse(model.fc_in._forward_hooks)
        self.assertFalse(model.fc_out._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main()
