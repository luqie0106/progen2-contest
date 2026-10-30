#!/usr/bin/env python3
"""Synthetic overlap/link checks, not a hardware performance test."""
import copy
import unittest

from analyze_launch_overhead import analyze


def fixture():
    return dict(traceEvents=[
        dict(ph="X", cat="user_annotation", name="timeline.generate", pid=1, tid=1, ts=0, dur=100),
        dict(ph="X", cat="user_annotation", name="timeline.forward.prefill", pid=1, tid=1, ts=0, dur=70),
        dict(ph="X", cat="cpu_op", name="aten::mul", pid=1, tid=1, ts=0, dur=70, args={"External id": 5}),
        dict(ph="X", cat="cuda_runtime", name="hipLaunchKernel", pid=1, tid=1, ts=10, dur=20,
             args={"External id": 5, "correlation": 7}),
        dict(ph="X", cat="kernel", name="example", pid=0, tid=0, ts=20, dur=30,
             args=dict(device=0, stream=0, correlation=7)),
        dict(ph="X", cat="gpu_memcpy", name="copy", pid=0, tid=0, ts=40, dur=20,
             args=dict(device=0, stream=1, correlation=8)),
    ])


class LaunchChecks(unittest.TestCase):
    def test_device_union_and_exclusive_cpu_idle_partition(self):
        summary, rows = analyze(fixture())
        self.assertEqual(summary["device_busy_union_us"], 40)
        self.assertEqual(summary["no_device_activity_us"], 60)
        self.assertEqual(summary["main_thread_wall_by_scope_us"]["launch_api"], 20)
        self.assertEqual(summary["no_device_activity_by_main_thread_scope_us"]["launch_api"], 10)
        self.assertEqual(summary["no_device_activity_by_main_thread_scope_us"]["aten_scope"], 20)
        self.assertEqual(summary["no_device_activity_by_main_thread_scope_us"]["unmarked"], 30)
        self.assertEqual(rows[0]["operator"], "aten::mul")
        self.assertEqual(rows[0]["linked_kernels"], 1)
        self.assertEqual(rows[0]["phase"], "prefill")
        self.assertEqual(summary["explicit_cpu_phase_windows"]["prefill"]["window_us"], 70)
        self.assertEqual(summary["explicit_cpu_phase_windows"]["outside_forward"]["window_us"], 30)

    def test_ambiguous_correlation_or_external_id_is_not_guessed(self):
        trace = fixture()
        duplicate_runtime = copy.deepcopy(trace["traceEvents"][3])
        duplicate_runtime.update(ts=31, dur=1)
        trace["traceEvents"].append(duplicate_runtime)
        trace["traceEvents"].append(copy.deepcopy(trace["traceEvents"][2]))
        summary, rows = analyze(trace)
        self.assertEqual(summary["kernel_links"], {"ambiguous": 1})
        self.assertTrue(all(row["operator"] == "unresolved" and not row["linked_kernels"] for row in rows))

    def test_other_threads_do_not_enter_main_thread_api_wall(self):
        trace = fixture()
        trace["traceEvents"][3]["tid"] = 2
        summary, rows = analyze(trace)
        self.assertEqual(summary["host_launch_api_count"], 1)
        self.assertEqual(summary["main_thread_api_wall_sum_us"], 0)
        self.assertEqual(summary["kernel_links"], {"unique_launch": 1})
        self.assertEqual(rows[0]["phase"], "other_cpu_thread")
        self.assertEqual(rows[0]["operator"], "unresolved")

    def test_unmarked_phases_and_duplicate_device_records(self):
        trace = fixture()
        del trace["traceEvents"][1]
        trace["traceEvents"].append(copy.deepcopy(trace["traceEvents"][-2]))
        summary, rows = analyze(trace)
        self.assertEqual(summary["duplicate_device_records_excluded"], 1)
        self.assertEqual(summary["device_busy_union_us"], 40)
        self.assertFalse(summary["phase_labels_available"])
        self.assertEqual(rows[0]["phase"], "unmarked")


if __name__ == "__main__":
    unittest.main()
