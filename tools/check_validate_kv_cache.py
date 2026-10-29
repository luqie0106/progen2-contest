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
                                  trace=False, output_root="unused", profile_only=False)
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
                source = validation.source_state()
                data.update(git_commit=source["commit"], git_branch=source["branch"])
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
                                  profile_load="load1_b1_l32_g256", profile_tokens=8, trace=False,
                                  profile_only=False)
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

    def test_branch_switch_stops_before_reading_or_combining_results(self):
        args = argparse.Namespace(device="cuda:0", warmup=3, repeat=5, rounds=2,
                                  profile_load="load1_b1_l32_g256", profile_tokens=8,
                                  trace=False, profile_only=False)
        original = {"commit": "one", "branch": "feat/kv-cache-opt", "tracked_diff_sha256": "same"}
        switched = {**original, "commit": "two", "branch": "feature/fp16-ablation"}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch.object(validation, "source_state", side_effect=[original, original, switched]), \
                    patch.object(validation, "run_command") as command, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Source changed"):
                    validation.execute(args, run)
            self.assertEqual(command.call_count, 1)
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["steps"][0]["source_after"], switched)
            self.assertFalse((run / "comparison.json").exists())

    def test_profile_only_has_two_profiles_without_benchmark_stages(self):
        args = argparse.Namespace(device="cuda:0", rounds=2, profile_only=True,
                                  profile_load="load1_b1_l32_g256", profile_tokens=8, trace=False)
        stages = list(validation.commands(args, Path("/tmp/kv-check")))
        self.assertEqual([step[0] for step in stages], ["profile-baseline", "profile-kv_static"])

    def test_four_variant_order_and_marginal_summary(self):
        args = argparse.Namespace(device="cuda:0", rounds=2, profile_only=False, warmup=3,
                                  repeat=5, profile_load="load1_b1_l32_g256", profile_tokens=8, trace=False)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            stages = list(validation.commands(args, run, validation.KV_ROPE_VARIANTS))
            self.assertEqual([item[0] for item in stages[:8]], [
                "bench-round1-baseline", "bench-round1-kv_static", "bench-round1-rope_cache", "bench-round1-kv_rope",
                "bench-round2-kv_rope", "bench-round2-rope_cache", "bench-round2-kv_static", "bench-round2-baseline"])
            self.assertEqual(len(stages[8:]), 4)
            steps = []
            for name, command, root, filename in stages[:8]:
                label = name.rsplit("-", 1)[1]
                value = {"baseline": 10, "kv_static": 10, "rope_cache": 8, "kv_rope": 7}[label]
                data = benchmark([value] * 3)
                data.update(git_commit="same", git_branch="exp/kv-rope")
                path = run / f"{name}.json"
                path.write_text(json.dumps(data))
                steps.append({"name": name, "result": str(path)})
            with contextlib.redirect_stdout(io.StringIO()):
                validation.write_comparison(run, steps, validation.KV_ROPE_VARIANTS)
            rows = json.loads((run / "comparison.json").read_text())
            self.assertEqual(len(rows), 3)
            combined = next(row for row in rows if row["variant"] == "kv_rope")
            self.assertAlmostEqual(combined["speedup_vs_rope"], 8 / 7)

    def test_mixed_revision_records_cannot_produce_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            steps = []
            for label, commit in (("baseline", "one"), ("kv_static", "two")):
                data = benchmark([1, 2, 3])
                data.update(git_commit=commit, git_branch="feat/kv-cache-opt")
                path = run / f"{label}.json"
                path.write_text(json.dumps(data))
                steps.append({"name": f"bench-round1-{label}", "result": str(path)})
            with self.assertRaisesRegex(RuntimeError, "different or unknown"):
                validation.write_comparison(run, steps)
            self.assertFalse((run / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
