#!/usr/bin/env python3
"""Local toy checks, or recompute the reports in one saved diagnostic directory."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import torch
from diagnose_precision import ROOT, build_reports, capture, comparison, reuse_reference


class Tokenizer:
    letters = "ACDEFGHIKLMNPQRSTVWY"

    def token_to_id(self, token):
        return self.letters.index(token)

    def id_to_token(self, index):
        return (self.letters + "12")[index]

    def encode(self, text):
        return SimpleNamespace(ids=[self.token_to_id(c) for c in text])


class ToyModel(torch.nn.Module):
    def __init__(self, flip):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.flip = flip
        self.histories = []

    def forward(self, input_ids, past_key_values, **kwargs):
        step = 0 if past_key_values is None else past_key_values
        self.histories.append(input_ids.clone())
        logits = torch.zeros((*input_ids.shape, 22))
        logits[:, -1, 0] = 1.001
        logits[:, -1, 1] = 1.0
        # Large non-amino-acid logits must never affect selection/top-k.
        logits[:, -1, 20] = 50
        if self.flip and step == 1:
            logits[:, -1, 1] += 0.002
        return SimpleNamespace(logits=logits, past_key_values=step + 1)


def toy(flip=False):
    # Exercise the unchanged real baseline generate() with a lightweight model.
    import importlib.util
    spec = importlib.util.spec_from_file_location("precision_test_baseline", ROOT / "baseline/solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solution = module.Solution.__new__(module.Solution)
    solution.torch = torch
    solution.device = torch.device("cpu")
    solution.tokenizer = Tokenizer()
    solution.allowed_ids = torch.arange(20)
    solution.model = ToyModel(flip)
    return solution


class Checks(unittest.TestCase):
    def test_real_generate_capture_and_shared_history(self):
        ref_solution, candidate = toy(), toy(True)
        ref = capture(ref_solution, ["AC", "CA"], 4)
        free = capture(candidate, ["AC", "CA"], 4)
        shared = capture(candidate, ["AC", "CA"], 4, ref["tokens"])
        self.assertEqual(ref["outputs"], ["AAAA"] * 2)
        self.assertEqual(free["outputs"], ["ACAA"] * 2)
        self.assertEqual(shared["outputs"], ref["outputs"])
        # Third call consumes the forced FP32 A, while free mode consumed C.
        self.assertTrue((candidate.model.histories[2] == 1).all())
        self.assertTrue((candidate.model.histories[6] == 0).all())
        loads = [{"id": "toy", "prefix_tokens": 2, "reference_outputs": ["AAAA"] * 2}]
        summary, first, details = build_reports({"toy": {"free": ref}}, {"toy": {"free": free, "shared": shared}}, loads, 10, True)
        self.assertEqual(summary["loads"][0]["same"], 6)
        self.assertEqual(summary["loads"][0]["first_divergence_by_sample"], [2, 2])
        self.assertEqual(summary["loads"][0]["first_shared_logits_difference_by_sample"], [2, 2])
        self.assertEqual(summary["loads"][0]["first_shared_token_divergence_by_sample"], [2, 2])
        self.assertEqual(first[0]["generated_position"], 2)
        self.assertEqual(len(details), 8)
        self.assertEqual(first[0]["shared_history"]["candidate"]["fp32_chosen_token_allowed_rank"], 2)
        self.assertEqual(len(candidate.model._forward_hooks), 0)

    def test_full_vocabulary_and_outside_topk(self):
        a = torch.arange(22, dtype=torch.float32)
        b = a.clone()
        b[19] = -10
        b[21] += 100
        report = comparison(a, b, list(range(20)), list(map(str, range(22))), 10, True)
        self.assertEqual(report["candidate"]["fp32_chosen_token_allowed_rank"], 20)
        self.assertEqual(report["max_absolute_error"], 100)
        self.assertEqual(report["allowed_max_absolute_error"], 29)
        self.assertIn(19, [r["token_id"] for r in report["candidate_union"]])

    def test_identical_ties_and_nonfinite(self):
        a = torch.zeros(22)
        report = comparison(a, a, list(range(20)), list(map(str, range(22))), 10, True)
        self.assertEqual(report["reference"]["argmax_token_id"], 0)
        self.assertEqual(report["reference"]["margin"], 0)
        self.assertIsNone(report["cosine_similarity"])
        solution = toy()
        def corrupt(module, inputs, output):
            output.logits[:] = float("nan")
        hook = solution.model.register_forward_hook(corrupt)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            capture(solution, ["AC"], 1)
        hook.remove()
        self.assertEqual(len(solution.model._forward_hooks), 0)

    def test_worker_processes_and_offline_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for role, flip in (("reference", False), ("candidate", True)):
                folder = run / role
                folder.mkdir()
                (folder / "solution.py").write_text(
                    "from check_precision_diagnostics import toy\n"
                    "class Solution:\n"
                    f"    def __new__(cls, **kwargs): return toy({flip!r})\n")
            loads = [{"id": "toy", "prefix_tokens": 2, "batch_size": 1,
                      "prefixes": ["AC"], "diagnostic_tokens": 4, "reference_outputs": ["AAAA"]}]
            config = {"run": str(run), "assets": str(run), "device": "cpu", "loads": loads,
                      "reference": str(run / "reference"), "candidate": str(run / "candidate"),
                      "native_warmup": 2, "native_repeats": 3}
            (run / "config.json").write_text(json.dumps(config))
            for role in ("reference", "candidate"):
                result = subprocess.run([sys.executable, str(ROOT / "tools/diagnose_precision.py"),
                                         "--worker", str(run / "config.json"), role],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                native = json.loads((run / f"{role}_toy_native.json").read_text())
                self.assertEqual(len(native["outputs_by_repeat"]), 3)
                self.assertTrue(native["all_repeats_equal"])
            ref = torch.load(run / "reference_capture.pt", weights_only=False)
            cand = torch.load(run / "candidate_capture.pt", weights_only=False)
            reports = build_reports(ref, cand, loads, 10, False)
            for name, report in zip(("summary", "first_divergence", "topk_comparison"), reports):
                (run / f"{name}.json").write_text(json.dumps(report))
            (run / "metadata.json").write_text(json.dumps({"status": "completed", "top_k": 10, "cosine": False}))
            check_saved(run)
            target = run / "reused"
            target.mkdir()
            source = reuse_reference(run, target, config)
            self.assertEqual(len(source["capture_sha256"]), 64)
            self.assertEqual((target / "reference_capture.pt").read_bytes(), (run / "reference_capture.pt").read_bytes())
            with self.assertRaisesRegex(ValueError, "config mismatch: device"):
                reuse_reference(run, target, {**config, "device": "cuda:0"})
            (run / "summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "does not match"):
                check_saved(run)

    def test_identical_reports(self):
        solution = toy()
        ref = capture(solution, ["AC"], 3)
        shared = capture(solution, ["AC"], 3, ref["tokens"])
        summary, first, details = build_reports({"x": {"free": ref}}, {"x": {"free": ref, "shared": shared}},
                                               [{"id": "x", "prefix_tokens": 2, "reference_outputs": ["AAA"]}], 10, False)
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["loads"][0]["first_shared_logits_difference_by_sample"], [None])
        self.assertEqual(summary["loads"][0]["first_shared_token_divergence_by_sample"], [None])
        self.assertEqual(first, [])
        self.assertTrue(all(r["max_absolute_error"] == 0 for r in details))


def check_saved(run):
    config = json.loads((run / "config.json").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata["status"] != "completed":
        raise ValueError("Diagnostic did not complete")
    ref = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)
    cand = torch.load(run / "candidate_capture.pt", map_location="cpu", weights_only=False)
    for collection in (ref, cand):
        for records in collection.values():
            for record in records.values():
                if record is not None and not torch.isfinite(record["logits"]).all():
                    raise ValueError("Non-finite saved logits")
    reports = build_reports(ref, cand, config["loads"], metadata["top_k"], metadata["cosine"])
    for name, expected in zip(("summary", "first_divergence", "topk_comparison"), reports):
        actual = json.loads((run / f"{name}.json").read_text())
        if actual != expected:
            raise ValueError(f"Saved {name} does not match captures")
    print("PRECISION_REPORT_CHECK_PASSED (saved data/report agreement; not benchmark acceptance)")


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        check_saved(Path(sys.argv[1]).expanduser().resolve())
    else:
        unittest.main()
