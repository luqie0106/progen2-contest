本轮已完成真实 DCU 采集和本地离线复核。完整原包保留于同目录，校验见 audit.json。

完整 Token 检查：13,824/13,824；120 次测量输出：138,240/138,240。
数值、源码身份、环境/资产一致性、原包清单哈希及四负载预注册性能门槛均通过。
保存报告与重算只存在跨平台浮点舍入差异，不影响任何门槛。

按 docs/SUBMISSION.md，各负载独立计 10 分性能分；总耗时比不能代表比赛成绩。
本轮每个负载 C 都快于 B，因此在相同正数全场参考时间下，四项性能分都增加。
缺少全场合格队伍最快时间且此处是 Benchmark 均值，不能给出正式比赛分数。
单轮组合成为 PERFORMANCE_CANDIDATE，可进入合并评审；尚未合并 integration/main。

# ABCCBA per-load review

A = original baseline; B = current optimized integration; C = frozen MLP combination.

| Load | A mean (s) | B mean (s) | C mean (s) | C/B time reduction | C/B per-load score increase* |
|---|---:|---:|---:|---:|---:|
| load1_b1_l32_g256 | 9.507228 | 5.471338 | 5.320879 | 2.7499% | 2.8277% |
| load2_b8_l32_g256 | 9.446290 | 5.517290 | 5.348279 | 3.0633% | 3.1601% |
| load3_b4_l32_g512 | 19.038097 | 11.136104 | 10.774309 | 3.2488% | 3.3579% |
| load4_b4_l512_g64 | 2.511702 | 1.404200 | 1.365749 | 2.7383% | 2.8154% |

*For the same per-load field-best reference time, score_C / score_B = time_B / time_C.
These are diagnostic repeated-run means, not official evaluator timings or awarded scores.

Official performance score: sum over four loads of 10 * field_best_time_i / team_time_i,
subject to per-load completion, valid output and >=80% consistency eligibility.
Each field-best time must come from eligible teams on the same hardware/card count.
Neither original baseline time nor the minimum of these ABCCBA samples is a substitute.
Field-best times are not provided; actual points and total point increase cannot be calculated.
Do not use the ratio of summed load times as a contest score or headline ranking.

For future tradeoffs, inspect every load and use official per-load references when available.
Every load improves; C beats B for any common positive reference times.

Frozen acceptance decision: PERFORMANCE_CANDIDATE; full-token gate: PASS.
The original frozen policy/raw report is preserved. No collection, timing, consistency or
dispatch changes are made by this presentation tool. Candidate acceptance is not a merge approval.
