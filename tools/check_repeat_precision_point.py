#!/usr/bin/env python3
"""CPU toy checks for repeated point capture and saved-evidence validation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from check_precision_diagnostics import toy
from diagnose_precision import capture, write_json
from repeat_precision_point import build_summary, check_saved, worker


class Checks(unittest.TestCase):
    def test_repeat_capture_prefix_and_offline_tamper(self):
        for position in (2, 3):
            with self.subTest(position=position), tempfile.TemporaryDirectory() as directory:
                run = Path(directory)
                ref = capture(toy(), ["AC"], 4)
                torch.save({"toy": {"free": ref}}, run / "reference_capture.pt")
                write_json(run / "reference_metadata.json", {"torch": torch.__version__, "hip": torch.version.hip,
                           "device": "cpu", "device_name": "cpu"})
                solutions = {}
                for role, flip in (("control", False), ("candidate", True)):
                    path = run / role
                    path.mkdir()
                    (path / "solution.py").write_text(
                        "from check_precision_diagnostics import toy\n"
                        "class Solution:\n"
                        f"    def __new__(cls, **kwargs): return toy({flip!r})\n")
                    solutions[role] = str(path)
                config = {"run": str(run), "load": {"id": "toy", "prefixes": ["AC"], "prefix_tokens": 2, "batch_size": 1},
                          "assets": str(run), "device": "cpu", "solutions": solutions,
                          "position": position, "sample": 0, "pair": ["A", "C"], "repeats": 2, "warmup": 1,
                          "reference_sha256": hashlib.sha256((run / "reference_capture.pt").read_bytes()).hexdigest()}
                write_json(run / "config.json", config)
                for role in ("control", "candidate"):
                    worker(run / "config.json", role)
                summary = build_summary(run)
                self.assertEqual(len(summary["observations"]), 8)
                for row in summary["observations"]:
                    if row["role"] == "control":
                        self.assertGreater(row["signed_pair_gap"], 0)
                        self.assertEqual(row["first_raw_argmax_difference_by_sample"], [None])
                    else:
                        self.assertEqual(row["first_raw_argmax_difference_by_sample"], [2])
                        if position == 2:
                            self.assertLess(row["signed_pair_gap"], 0)
                        if position == 3:
                            self.assertEqual(row["whole_batch_history_matches_fp32_at_point"], row["mode"] == "shared")
                write_json(run / "summary.json", summary)
                write_json(run / "metadata.json", {"status": "completed"})
                check_saved(run)
                summary["observations"][0]["signed_pair_gap"] = 999
                write_json(run / "summary.json", summary)
                with self.assertRaisesRegex(ValueError, "Summary disagrees"):
                    check_saved(run)
                config["reference_sha256"] = "bad"
                write_json(run / "config.json", config)
                with self.assertRaisesRegex(ValueError, "Reference capture hash mismatch"):
                    build_summary(run)


if __name__ == "__main__":
    unittest.main()
