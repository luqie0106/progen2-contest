#!/usr/bin/env python3
"""Local orchestration checks only; no DCU or performance validation."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import validate_kv_cache as validation


def benchmark(times, same=4):
    return {"status": "completed", "loads": [{"load_id": "load1", "runs": [
        {"time_s": value, "same": same, "total": 4} for value in times]}]}


class ValidationChecks(unittest.TestCase):
    def test_summary_uses_medians_and_exposes_mismatch(self):
        row = validation.benchmark_summary(benchmark([10, 11, 90]), benchmark([5, 6, 80], 3))[0]
        self.assertEqual(row["baseline_median_s"], 11)
        self.assertEqual(row["kv_static_median_s"], 6)
        self.assertAlmostEqual(row["speedup"], 11 / 6)
        self.assertFalse(row["all_runs_exact"])

    def test_both_benchmarks_profiles_and_exact_accounting_paths(self):
        args = argparse.Namespace(device="cuda:0", warmup=3, repeat=5, rounds=2,
                                  profile_load="load1_b1_l32_g256", profile_tokens=8,
                                  trace=False, output_root="unused")
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)

            def fake_command(command, log):
                calls.append(command)
                if "--output-root" not in command:
                    target = Path(command[-1])
                    self.assertTrue((target / "metadata.json").is_file())
                    self.assertIn(run, target.parents)
                    return
                root = Path(command[command.index("--output-root") + 1])
                output = root / "this-run"
                output.mkdir(parents=True)
                is_bench = "benchmark_inference.py" in command[2]
                times = {"round1-baseline": [10, 20, 90], "round1-kv_static": [5, 10, 15],
                         "round2-baseline": [12, 24, 36], "round2-kv_static": [8, 16, 24]}
                data = benchmark(times[root.name]) if is_bench else {"status": "completed"}
                filename = "result.json" if is_bench else "metadata.json"
                (output / filename).write_text(json.dumps(data))

            with patch.object(validation, "run_command", side_effect=fake_command), contextlib.redirect_stdout(io.StringIO()):
                validation.execute(args, run)
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual([step["name"] for step in manifest["steps"]],
                             ["bench-round1-baseline", "bench-round1-kv_static",
                              "bench-round2-kv_static", "bench-round2-baseline",
                              "profile-baseline", "profile-kv_static"])
            self.assertEqual(len(calls), 8)
            profiles = [call for call in calls if "--profile-tokens" in call]
            self.assertEqual(len(profiles), 2)
            self.assertTrue(all(call[call.index("--profile-tokens") + 1] == "8" for call in profiles))
            self.assertTrue(all("--trace" not in call for call in profiles))
            self.assertTrue((run / "comparison.json").is_file())
            rows = json.loads((run / "comparison.json").read_text())
            self.assertEqual(len(rows[0]["rounds"]), 2)
            self.assertEqual(rows[0]["baseline_median_s"], 22)
            self.assertEqual(rows[0]["kv_static_median_s"], 12.5)
            self.assertEqual(rows[0]["rounds"][1]["speedup"], 1.5)

    def test_failure_is_saved_and_stops_later_stages(self):
        args = argparse.Namespace(device="cuda:0", warmup=3, repeat=5, rounds=2,
                                  profile_load="load1_b1_l32_g256", profile_tokens=8, trace=False)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch.object(validation, "run_command", side_effect=subprocess.CalledProcessError(3, ["fake"])) as command:
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
                    validation.execute(args, run)
            self.assertEqual(command.call_count, 1)
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["steps"][0]["status"], "failed")
            self.assertFalse((run / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
