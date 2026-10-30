#!/usr/bin/env python3
"""Synthetic interval/correlation tests and local CPU hook/sampler checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from timeline_report import analyze, union_duration, compare_pair, equivalent


def fixture():
    def cpu(category, name, start, duration, correlation=None, tid=1):
        return dict(ph="X", cat=category, name=name, ts=start, dur=duration,
                    pid=10, tid=tid, args={} if correlation is None else {"correlation": correlation})
    def gpu(name, start, duration, correlation, stream):
        return dict(ph="X", cat="kernel", name=name, ts=start, dur=duration, pid=0, tid=stream,
                    args=dict(device=0, stream=stream, correlation=correlation))
    return dict(traceEvents=[
        cpu("user_annotation", "timeline.generate", 0, 100),
        cpu("user_annotation", "timeline.forward.prefill", 1, 14),
        cpu("user_annotation", "timeline.forward.decode.0001", 20, 25),
        cpu("cuda_runtime", "hipLaunchKernel", 2, 1, 11),
        cpu("cuda_runtime", "hipLaunchKernel", 25, 1, 12),
        cpu("cuda_runtime", "hipStreamSynchronize", 90, 2),
        gpu("prefill-kernel", 40, 20, 11, 1),
        gpu("decode-kernel", 50, 30, 12, 2),
        cpu("gpu_user_annotation", "timeline.generate", 0, 100),
    ])


class TimelineChecks(unittest.TestCase):
    def test_float_recalculation_tolerance_does_not_hide_count_or_schema_changes(self):
        self.assertTrue(equivalent({"cpu_us": 388624.00200000004}, {"cpu_us": 388624.002}))
        self.assertFalse(equivalent({"cpu_us": 388624.002}, {"cpu_us": 388625.002}))
        self.assertFalse(equivalent({"calls": 10218}, {"calls": 10219}))
        self.assertFalse(equivalent({"calls": 10218}, {"other": 10218}))
        self.assertFalse(equivalent({"start_us": 2469156225574.722}, {"start_us": 2469156225575.722}))

    def test_union_clips_and_merges_overlapping_streams(self):
        busy, gaps = union_duration([(-5, 2), (1, 4), (7, 12)], (0, 10))
        self.assertEqual(busy, 7)
        self.assertEqual(gaps, [3])

    def test_kernel_ownership_uses_correlation_not_gpu_time(self):
        result = analyze(fixture(), batch=8, tokens=2)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["whole"]["kernel_duration_sum_us"], 50)
        self.assertEqual(result["whole"]["kernel_busy_union_us"], 40)
        self.assertEqual(result["whole"]["kernel_timeline_idle_ratio"], .6)
        self.assertEqual(result["whole"]["kernel_activities_per_generated_step"], 1)
        self.assertEqual(result["whole"]["kernel_activities_per_generated_character"], .125)
        self.assertEqual(result["phases"]["prefill"]["owned_kernel_duration_sum_us"], 20)
        self.assertEqual(result["phases"]["decode"]["owned_kernel_duration_sum_us"], 30)

    def test_ambiguous_and_missing_links_stay_unattributed(self):
        trace = fixture()
        trace["traceEvents"].append(copy.deepcopy(trace["traceEvents"][3]))
        trace["traceEvents"][7]["args"]["correlation"] = 99
        result = analyze(trace, 1, 2)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["runtime_links"]["ambiguous_runtime"], 1)
        self.assertEqual(result["runtime_links"]["missing_runtime"], 1)
        self.assertEqual(result["phases"]["unattributed"]["owned_kernel_activity_count"], 2)

    def test_annotations_do_not_count_and_duplicates_are_removed(self):
        trace = fixture()
        trace["traceEvents"].append(copy.deepcopy(trace["traceEvents"][6]))
        result = analyze(trace, 1, 2)
        self.assertEqual(result["whole"]["kernel_activity_count"], 2)
        self.assertEqual(result["duplicate_device_records_excluded"], 1)

    def test_no_devices_or_multiple_devices_cannot_produce_idle_claim(self):
        trace = fixture()
        trace["traceEvents"] = [e for e in trace["traceEvents"] if e.get("cat") != "kernel"]
        with self.assertRaisesRegex(ValueError, "No captured"):
            analyze(trace, 1, 2)
        trace = fixture()
        trace["traceEvents"][7]["args"]["device"] = 1
        with self.assertRaisesRegex(ValueError, "one explicit device"):
            analyze(trace, 1, 2)

    def test_graph_api_is_separate_from_kernel_api_count(self):
        trace = fixture()
        trace["traceEvents"][3]["name"] = "hipGraphLaunch"
        result = analyze(trace, 1, 2)
        self.assertEqual(result["host_graph_launch_api_counts"]["prefill"], {"hipGraphLaunch": 1})
        self.assertNotIn("prefill", result["host_kernel_launch_api_counts"])
        self.assertEqual(result["phases"]["prefill"]["owned_kernel_activity_count"], 1)

    def test_gap_submission_relation_does_not_imply_cpu_causality(self):
        trace = fixture()
        trace["traceEvents"][2]["dur"] = 55
        trace["traceEvents"][4]["ts"] = 55
        trace["traceEvents"][6]["dur"] = 5
        trace["traceEvents"][7].update(ts=60, dur=5)
        result = analyze(trace, 1, 2)
        self.assertEqual(result["inter_kernel_gaps"]["count"], 1)
        self.assertEqual(result["inter_kernel_gaps"]["relation_counts"],
                         {"next_launch_started_after_gap_start": 1})
        self.assertEqual(result["inter_kernel_gaps"]["largest"][0]["duration_us"], 15)
        trace["traceEvents"][4]["ts"] = 25
        result = analyze(trace, 1, 2)
        self.assertEqual(result["inter_kernel_gaps"]["relation_counts"],
                         {"next_launch_returned_before_gap_start": 1})

    def test_missing_identity_does_not_claim_unique_density(self):
        trace = fixture()
        del trace["traceEvents"][6]["args"]["stream"]
        result = analyze(trace, 1, 2)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["records_missing_device_identity_fields"], 1)
        self.assertIsNone(result["whole"]["kernel_activities_per_generated_step"])

    def test_pair_recomputes_saved_results_and_rejects_configuration_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for submission in ("baseline", "rope_sdpa"):
                run = root / submission / "load_fixture" / "capture"
                run.mkdir(parents=True)
                metadata = dict(status="completed", batch_size=1, profile_tokens=2,
                    controls=[dict(wall_s=.1, main_thread_cpu_per_wall=.5, process_cpu_per_wall=.6,
                                   same=2, total=2) for _ in range(3)],
                    sampled_control=dict(same=2, total=2), profile_consistency=dict(same=2, total=2),
                    source=dict(commit="fixture", branch="fixture", diff_sha256="fixture"),
                    torch="fixture", hip="fixture", device_name="fixture", cpu_threads=1, cpu_interop_threads=1,
                    float32_matmul_precision="highest", matmul_allow_tf32=False,
                    thread_environment={}, runtime_environment={}, cpu_affinity=[0],
                    options=dict(submission=submission, load="load_fixture", tokens=2,
                                 modules=False, with_stack=False, device="cuda:0"))
                (run / "metadata.json").write_text(json.dumps(metadata))
                (run / "timeline.trace.json").write_text(json.dumps(fixture()))
                (run / "timeline.json").write_text(json.dumps(analyze(fixture(), 1, 2)))
                paths.append(run / "metadata.json")
            result = compare_pair(root)
            self.assertEqual(len(result["captures"]), 2)
            self.assertEqual(result["comparisons"][0]["diagnostic_control_time_change_percent"], 0)
            changed = json.loads(paths[1].read_text())
            changed["options"]["modules"] = True
            paths[1].write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "Mixed source/environment"):
                compare_pair(root)

    def test_interleaved_other_work_is_not_counted_as_device_idle(self):
        trace = fixture()
        trace["traceEvents"] += [
            dict(ph="X", cat="cuda_runtime", name="hipMemcpyAsync", ts=4, dur=1, pid=10, tid=1,
                 args=dict(correlation=13)),
            dict(ph="X", cat="gpu_memcpy", name="HtoD", ts=5, dur=1, pid=0, tid=1,
                 args=dict(device=0, stream=1, correlation=13)),
            dict(ph="X", cat="cuda_runtime", name="hipLaunchKernel", ts=17, dur=1, pid=10, tid=1,
                 args=dict(correlation=14)),
            dict(ph="X", cat="kernel", name="token-selection", ts=20, dur=10, pid=0, tid=1,
                 args=dict(device=0, stream=1, correlation=14)),
        ]
        result = analyze(trace, 1, 2)
        prefill = result["phases"]["prefill"]
        self.assertEqual(prefill["owned_kernel_activity_count"], 1)
        self.assertEqual(prefill["kernel_busy_union_us"], 30)
        self.assertEqual(prefill["any_device_busy_union_us"], 31)


if __name__ == "__main__":
    unittest.main()
