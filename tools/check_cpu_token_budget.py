#!/usr/bin/env python3
"""Synthetic tests for exclusive CPU scope wall budgets, not CPU-time estimation."""
import unittest
from cpu_token_budget import analyze_trace, BUCKETS


def fixture():
    def event(cat, name, start, duration):
        return dict(ph="X", cat=cat, name=name, ts=start, dur=duration, pid=1, tid=1)
    return dict(traceEvents=[
        event("user_annotation", "timeline.generate", 0, 20),
        event("user_annotation", "timeline.forward.prefill", 2, 6),
        event("user_annotation", "timeline.forward.decode.0001", 10, 6),
        event("cpu_op", "aten::outer", 3, 4),
        event("cpu_op", "aten::inner", 4, 2),
        event("cuda_runtime", "hipLaunchKernel", 4, 1),
        event("cuda_runtime", "hipStreamSynchronize", 6, .5),
        event("cpu_op", "aten::other", 11, 3),
        event("cuda_runtime", "hipLaunchKernel", 12, 1),
        event("cuda_runtime", "hipDeviceSynchronize", 17, 2),
    ])


class BudgetChecks(unittest.TestCase):
    def test_nested_aten_and_runtime_are_not_double_counted(self):
        result = analyze_trace(fixture())
        row = result["tokens"][0]
        self.assertEqual(row["observed_wall_us"], 8)
        self.assertEqual(row["aten_native_excluding_runtime_scope_wall_us"], 2.5)
        self.assertEqual(row["hip_runtime_excluding_sync_scope_wall_us"], 1)
        self.assertEqual(row["sync_or_blocking_copy_scope_wall_us"], .5)
        self.assertEqual(row["unattributed_scope_wall_us"], 4)
        self.assertEqual(sum(row[key] for key in BUCKETS), 8)

    def test_last_token_includes_tail_and_unavailable_cpu_components_stay_unknown(self):
        result = analyze_trace(fixture())
        row = result["tokens"][-1]
        self.assertEqual(row["post_forward_wall_us"], 4)
        self.assertEqual(row["sync_or_blocking_copy_scope_wall_us"], 2)
        self.assertEqual(result["request_tail_after_last_forward"]["observed_wall_us"], 4)
        self.assertEqual(result["request_preparation"]["observed_wall_us"], 2)
        self.assertTrue(all(value is None for value in result["unavailable_actual_cpu_times"].values()))
        self.assertEqual(sum(row["observed_wall_us"] for row in result["tokens"]) + 2, 20)
        self.assertIsNone(result["averages"]["decode_excluding_final_token"])

    def test_wrong_token_order_rejected(self):
        trace = fixture()
        trace["traceEvents"][2]["name"] = "timeline.forward.decode.0002"
        with self.assertRaisesRegex(ValueError, "step order"):
            analyze_trace(trace)


if __name__ == "__main__":
    unittest.main()
