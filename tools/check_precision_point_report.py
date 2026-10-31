#!/usr/bin/env python3
"""Regression checks: alternate observations must change report prose as well as tables."""
from copy import deepcopy
import unittest
from analyze_precision_point import compute_statistics, render_report


def fixture():
    rows = []
    for role in ("control", "candidate"):
        for mode in ("shared", "free"):
            for repeat in (1, 2):
                rows.append({"role": role, "mode": mode, "repeat": repeat,
                             "signed_pair_gap": repeat * 0.001,
                             "whole_batch_history_matches_fp32_at_point": True,
                             "first_raw_argmax_difference_by_sample": [None] * 8,
                             "comparison": {"allowed_max_absolute_error": 0.01,
                                            "candidate": {"argmax_token_id": 9, "topk": [{"token": "E"}]}}})
    return {"observations": rows, "position": 100, "sample_index": 4, "pair": ["E", "D"]}


def render(summary):
    return "\n".join(render_report(summary, {"load": {"batch_size": 8, "prefix_tokens": 32}, "warmup": 0},
                                   compute_statistics(summary), "hash", "run", {}))


class Checks(unittest.TestCase):
    def test_changed_winners_and_repeats_change_conclusions(self):
        baseline = fixture()
        original = render(baseline)
        self.assertIn("FP16候选/shared实际选D：0/2", original)
        self.assertIn("未观察到多个实际赢家", original)
        changed = deepcopy(baseline)
        row = next(r for r in changed["observations"] if r["role"] == "candidate" and r["mode"] == "shared")
        row["signed_pair_gap"] = -0.003
        row["first_raw_argmax_difference_by_sample"][4] = 100
        row["comparison"]["candidate"] = {"argmax_token_id": 8, "topk": [{"token": "D"}]}
        updated = render(changed)
        self.assertIn("FP16候选/shared实际选D：1/2", updated)
        self.assertIn("实际赢家仍发生运行间变化", updated)
        self.assertIn("约5倍", updated)
        self.assertNotIn("40.5", updated)
        self.assertNotIn("6/10", updated)
        control = next(r for r in changed["observations"] if r["role"] == "control" and r["mode"] == "free")
        control["signed_pair_gap"] = -0.001
        control["comparison"]["candidate"] = {"argmax_token_id": 8, "topk": [{"token": "D"}]}
        self.assertIn("FP32控制/free实际选D：1/2", render(changed))

    def test_zero_control_range_and_nonmatching_histories(self):
        summary = fixture()
        for row in summary["observations"]:
            row["signed_pair_gap"] = 0
            row["whole_batch_history_matches_fp32_at_point"] = False
        report = render(summary)
        self.assertIn("比例未定义", report)
        self.assertIn("捕获数：0/8", report)
        self.assertNotIn("仍发生运行间变化", report)


if __name__ == "__main__":
    unittest.main()
