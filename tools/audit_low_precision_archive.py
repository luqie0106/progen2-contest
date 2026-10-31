#!/usr/bin/env python3
"""Reproduce the offline audit of the seven explicitly named experiment groups."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
from review_precision_results import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    groups = ["0-baseline", "1-linear-fp16", "2-mlp-fp16", "3-linear-bf16", "4-mlp-bf16", "5-attn-fp16", "6-attn-bf16"]
    records, audits = {}, {}
    for group in groups:
        paths = list((root / "run/q" / group).glob("*/result.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one result for {group}: {paths}")
        records[group] = json.loads(paths[0].read_text(encoding="utf-8"))
        audits[group] = review(paths[0])
        if audits[group]["issues"] or records[group]["status"] != "completed":
            raise ValueError(f"Invalid result for {group}")
    log = (root / "bench2.log").read_text(encoding="utf-8")
    blocks = re.split(r"Benchmark output: ", log)[1:]
    checked = 0
    for block in blocks:
        group = block.splitlines()[0].split("/")[-2]
        matches = re.findall(r"\[([^\]]+)\] run (\d+): ([\d.]+)s, same=(\d+)/(\d+), consistency=([\d.]+)%", block)
        expected = [(load["load_id"], r) for load in records[group]["loads"] for r in load["runs"]]
        if len(matches) != len(expected):
            raise ValueError(f"Log run count mismatch: {group}")
        for (load_id, iteration, time, same, total, rate), (key, run) in zip(matches, expected):
            assert load_id == key and int(iteration) == run["iteration"]
            assert abs(float(time) - run["time_s"]) <= 0.00000051
            assert (int(same), int(total)) == (run["same"], run["total"])
            assert abs(float(rate) - 100 * run["same"] / run["total"]) <= 0.00501
            checked += 1
    assert len(blocks) == 7 and checked == 84
    gemm = json.loads((root / "gemm-probe.json").read_text())
    projections = {p["name"]: p for p in gemm["projections"]}
    gemm_rows = []
    for row in gemm["records"]:
        p = projections[row["projection"]]
        speeds = {}
        for dtype, ms in row["ms"].items():
            gflops = 2 * row["n"] * p["k"] * p["m"] / (ms * 1e6)
            weight_gbps = p["k"] * p["m"] * (4 if dtype == "fp32" else 2) / (ms * 1e6)
            # Timings are rounded to 6 decimals; derived fields used unrounded times.
            assert abs(gflops / row["gflops"][dtype] - 1) < 0.001
            assert abs(weight_gbps / row["weight_gbps"][dtype] - 1) < 0.002
            if dtype != "fp32":
                speed = row["ms"]["fp32"] / ms
                assert abs(speed - row["speedup"][dtype]) < 0.001
                verdict = gemm["verdict"].get(f"{row['projection']}@N{row['n']}")
                if verdict:
                    assert verdict[dtype] == row["speedup"][dtype]
                speeds[dtype] = speed
        gemm_rows.append({**row, "recomputed_speedup": speeds})
    report = ["# 六组低精度实验离线复核", "",
              "归档含1组 baseline 与6组候选，每组4负载、每负载3次计时，共84次。SHA256 与服务器一致：`17b4d0488e546b4f98aef5ed5cd0a7b9aed8eb27d4e4c4030ed4171d5186ace7`。",
              "", "JSON 中 same/total、consistency_rate、exact_match 相互一致；84条日志与JSON的计时（6位小数舍入）、匹配计数及百分比均一致。耗时是原始测量的重新整理，未重新运行推理。没有实际生成序列，不能独立复算逐Token匹配计数。", "",
              "## 耗时中位数与本轮 baseline 比较", "",
              "括号内为耗时增加百分比 `(候选中位数 / baseline中位数 - 1) × 100%`；四负载不合并为单一评分。", "",
              "|组|L1 秒|L2 秒|L3 秒|L4 秒|", "|---|---:|---:|---:|---:|"]
    baselines = [statistics.median(r["time_s"] for r in l["runs"]) for l in records["0-baseline"]["loads"]]
    for group, data in records.items():
        values = []
        for i, load in enumerate(data["loads"]):
            median = statistics.median(r["time_s"] for r in load["runs"])
            values.append(f"{median:.6f}" + (f" (+{100*(median/baselines[i]-1):.2f}%)" if group != "0-baseline" else ""))
        report.append("|" + "|".join([group] + values) + "|")
    report += ["", "L1=B1/L32/G256；L2=B8/L32/G256；L3=B4/L32/G512；L4=B4/L512/G64。", "",
               "## 全部逐次记录", "", "一致率分母按各负载分别保留；三次是同一负载的重复观测，不是三倍独立样本。", "",
               "|组|负载|三次耗时（秒）|三次匹配数/每次分母|三次一致率|", "|---|---|---|---|---|"]
    for group, data in records.items():
        for load in data["loads"]:
            runs = load["runs"]
            report.append(f"|{group}|{load['load_id']}|" + ", ".join(f"{r['time_s']:.6f}" for r in runs) + "|" + ", ".join(f"{r['same']}/{r['total']}" for r in runs) + "|" + ", ".join(f"{100*r['same']/r['total']:.4f}%" for r in runs) + "|")
    report += ["", "## 结论修订", "",
               "- 六组候选四负载的耗时中位数全部高于本轮 baseline。不能由 GEMM 加速宣称端到端加速。此为串行分组观测，未做交错ABBA，不能排除时段漂移。",
               "- baseline 与 MLP FP16 的全部12次计数均为100%；MLP FP16 仅能表述为本轮观测一致，不能保证其他输入或重复运行。",
               "- linear FP16 与 attention FP16 的L2前两次为2048/2048，第三次为1971/2048（96.2402%）；不能称FP16稳定100%，也不能把1971/2048概括为三次都如此。",
               "- 三组BF16在L2、L3均有不一致。MLP BF16的L2三次相同，但L3匹配数为1450、1259、1450；不能概括为确定性输出。其他组计数波动也只证明匹配计数不同，不证明根因。",
               "- 日志metadata中的precision='fp32'与quant_dtype='fp16/bf16'同时存在；前者不能作为候选全模型纯FP32的证据。六组候选commit均为3bc676e9e4013d0db008a7fb2bc7151fecbe824f，baseline为5a980e78aa5b5c5961674f369e1ed3451f4fbefb。原结果包缺候选源码与环境变量快照；后续已从Git分支取回相同提交的源码并另行归档。源码确认scope作用于不同组件，但不证明真实硬件的内部累加类型。",
               "", "后续已从origin/feat/quant-components的31cc2df取回含更正说明的原报告，并在本地docs/QUANT_COMPONENTS.md修订残留冲突；尚未提交或推送。", "",
               "## GEMM复核", "",
               f"共{len(gemm_rows)}种投影/形状记录。由保存的ms重算加速比、GFLOPS与weight_gbps，与原字段在显示舍入容差内一致；verdict抽样汇总与records一致。weight_gbps是权重大小除耗时的估算值，不是测得的HBM流量或带宽。", "",
               "|投影|N|FP16加速比|BF16加速比|FP16 max_abs_diff|BF16 max_abs_diff|", "|---|---:|---:|---:|---:|---:|"]
    for r in gemm_rows:
        report.append(f"|{r['projection']}|{r['n']}|{r['recomputed_speedup']['fp16']:.3f}|{r['recomputed_speedup']['bf16']:.3f}|{r['max_abs_diff']['fp16']:.6g}|{r['max_abs_diff']['bf16']:.6g}|")
    report += ["", "N=1时五种投影的FP16全部慢于FP32；BF16仅qkv_proj、fc_in、fc_out加速。N=8的lm_head两种低精度也都慢于FP32。收益依赖形状和投影；不能说低精度GEMM普遍更快。后续已从原实验提交取回探针源码：固定种子23的随机输入与权重，F.linear无bias，计时使用设备Event与同步，N≤8/≤256/2048分别重复60/25/8次并预热6/3/3次。原输出未保存实际启动命令及内核证据，仍不能确认实际模型内核。保存的max_abs_diff只能作为该探针误差观测，不能替代模型生成一致率。", "",
               "## 下一步精度定位", "",
               "沿用 docs/LOW_PRECISION_REVIEW.md 的错峰串行流程。优先复现L2的linear/attention FP16第三次失配，再查BF16的L2、L3。对同一固定候选及同一输入重复诊断，保留每轮目录；先核对FP32自比较稳定性，再取共享FP32历史下首次全词表/候选集logits差异、首次argmax翻转，以及两方top-1/top-2 margin。不能用三次匹配计数反推首次分歧位置。当前未运行DCU。", ""]
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file() and p.name not in ("AUDIT.md", "audit.json")}
    (root / "audit.json").write_text(json.dumps({"sha256": manifest, "log_rows_checked": checked, "results": audits, "gemm": gemm_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "AUDIT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"AUDIT_PASSED: {checked} benchmark runs, {len(gemm_rows)} GEMM shapes; {root / 'AUDIT.md'}")


if __name__ == "__main__":
    main()
