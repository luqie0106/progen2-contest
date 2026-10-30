#!/usr/bin/env python3
"""Local CPU checks of the new hooks/sampler; not HIP collection evidence."""
import time
from types import SimpleNamespace
import unittest

import torch
from profile_inference import ModuleScopes
from sample_cpu_hcu import ForwardPhases, PythonSamples, timed_generate


class CaptureChecks(unittest.TestCase):
    def test_phase_and_optional_module_scopes_are_properly_nested(self):
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()).eval()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            scopes = ModuleScopes(model, torch, torch.profiler.record_function)
            phases = ForwardPhases(model, torch.profiler.record_function)
            for _ in range(3):
                model(torch.randn(1, 8))
            phases.close()
            scopes.close()
        phases = [e for e in prof.events() if e.name.startswith("timeline.forward.")]
        self.assertEqual(len(phases), 3)
        self.assertEqual(phases[0].name, "timeline.forward.prefill")
        self.assertTrue(all(e.cpu_parent.name.startswith("module::<root>") for e in phases))
        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(model._forward_hooks)

    def test_python_sampler_records_phase_and_no_tensor_contents(self):
        phases = SimpleNamespace(phase="decode")
        sampler = PythonSamples(phases, interval_s=.002)
        sampler.start()
        time.sleep(.03)
        result = sampler.finish()
        self.assertGreater(result["sample_count"], 0)
        self.assertTrue(all(row["phase"] == "decode" for row in result["stacks"]))
        self.assertIn("GIL", result["limitation"])

    def test_control_cpu_time_is_separate_from_wall(self):
        class Solution:
            def reset(self):
                pass
            def generate(self, prefixes, tokens):
                time.sleep(.01)
                return ["A"]
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda device: None))
        output, values = timed_generate(Solution(), ["A"], 1, fake_torch, "unused")
        self.assertEqual(output, ["A"])
        self.assertGreaterEqual(values["wall_s"], .009)
        self.assertLess(values["main_thread_cpu_per_wall"], .5)


if __name__ == "__main__":
    unittest.main()
