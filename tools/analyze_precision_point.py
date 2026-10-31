#!/usr/bin/env python3
"""Validate and summarize the attention FP16 repeated E/D decision captures."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from repeat_precision_point import check_saved, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check_saved(args.run)
    summary = read(args.run / "summary.json")
    config = read(args.run / "config.json")
    if (summary["position"], summary["sample_index"], summary["pair"]) != (100, 4, ["E", "D"]):
        raise ValueError("This report is specifically for sample 4, position 100, E/D")
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    groups = []
    for role in ("control", "candidate"):
        for mode in ("shared", "free"):
            rows = [r for r in summary["observations"] if r["role"] == role and r["mode"] == mode]
            gaps = [r["signed_pair_gap"] for r in rows]
            winners = Counter(r["comparison"]["candidate"]["topk"][0]["token"] for r in rows)
            groups.append({"role": role, "mode": mode, "n": len(rows), "gap_min": min(gaps), "gap_max": max(gaps),
                           "gap_range": max(gaps) - min(gaps), "gap_mean": statistics.mean(gaps),
                           "gap_population_std": statistics.pstdev(gaps), "negative": sum(g < 0 for g in gaps),
                           "zero": sum(g == 0 for g in gaps), "winners": dict(winners),
                           "matching_batch_histories": sum(r["whole_batch_history_matches_fp32_at_point"] for r in rows),
                           "max_allowed_error_at_point": max(r["comparison"]["allowed_max_absolute_error"] for r in rows)})
    assert all(g["matching_batch_histories"] == g["n"] == 10 for g in groups)
    for row in summary["observations"]:
        firsts = row["first_raw_argmax_difference_by_sample"]
        assert all(pos is None for i, pos in enumerate(firsts) if i != 4)
        assert firsts[4] == (100 if row["signed_pair_gap"] < 0 else None)
        assert row["comparison"]["candidate"]["topk"][0]["token"] == ("D" if row["signed_pair_gap"] < 0 else "E")
    lines = ["# Attention FP16第100步重复定位复核", "",
             f"原始包SHA256：`{archive_sha}`。运行目录：`{args.run.name}`；脚本提交由原metadata记录。",
             "", "完整40次捕获已由原始Logits/Token重建summary，检查通过。B8/L32，观察到生成第100步即止；sample_index=4，位置从1开始。所有40次捕获在第100步之前，整个B8的Token历史均与固定FP32参考相同。", "",
             "## E−D差值与实际赢家", "",
             "|角色/路径|最小E−D|最大E−D|峰峰差|E/D赢家次数|负差值次数|", "|---|---:|---:|---:|---|---:|"]
    for g in groups:
        lines.append(f"|{g['role']}/{g['mode']}|{g['gap_min']:.12g}|{g['gap_max']:.12g}|{g['gap_range']:.12g}|E={g['winners'].get('E',0)}, D={g['winners'].get('D',0)}|{g['negative']}/{g['n']}|")
    lines += ["", "FP16共享历史6/10次实际选D，自由生成4/10次实际选D；其余选E，没有其他Token获胜或E/D同分。所有FP16捕获的首次原始argmax分歧只可能是sample4第100步，其他样本在100步窗口内均未分歧。FP32控制20次捕获均选E且无任何Token分歧。", "",
              "## 逐轮差值", "", "奇数轮shared先执行，偶数轮free先执行；每个角色仅加载一次模型，预热两次。", "",
              "|轮次|FP32 shared|FP32 free|FP16 shared|FP16 free|", "|---|---:|---:|---:|---:|"]
    lookup = {(r["role"], r["mode"], r["repeat"]): r for r in summary["observations"]}
    for repeat in range(1, 11):
        values = [lookup[role, mode, repeat]["signed_pair_gap"] for role, mode in (("control", "shared"), ("control", "free"), ("candidate", "shared"), ("candidate", "free"))]
        lines.append("|" + str(repeat) + "|" + "|".join(f"{v:.12g}" for v in values) + "|")
    lines += ["", "## 结论边界", "",
              "- 本轮确认：固定Token历史不能消除attention FP16的E/D排序变化。自由路径在观察点之前的整个batch也未偏离参考，因此不能将本次变化解释为此前生成了不同Token。",
              "- FP32本身有微小数值波动，但本轮20次均未改变赢家。共享路径E-D峰峰差为0.000030517578125；FP16共享路径为0.0012359619140625，约为前者40.5倍。这是本轮差值范围的对比，不是误差界、显著性检验或根因证明。",
              "- 6/10与4/10是本轮观测次数，不是已估计的独立翻转概率；交替顺序、模型进程和硬件状态可能影响观测。控制和候选在不同子进程、不同时间段串行运行，没有角色间ABBA控制。",
              "- 同一Token历史不保证同一隐藏状态或KV数值。尚不能区分候选历史数值累积、当前步Attention或其他计算的贡献；参数均为FP32也不代表attention matmul操作数为FP32，metadata确认候选scope=attn、dtype=fp16、27个模块。",
              "- 所有Logits证据来自Hook捕获，不能证明Hook对原生路径无影响；该100步诊断不替代完整256步性能和一致率验收。", "",
              "## 下一步受控实验", "",
              "在sample4第100步的候选模型中捕获固定的逐层Q/K/V输入与相关mask，脱离生成循环重复相同Attention输入，检查输出是否波动；并与固定前缀、无历史KV复用的重算路径对照。先保留原始dtype、形状、stride、scale与mask，再考虑按层定位。这样才能区分固定操作数计算变化与历史KV/隐藏状态变化。该工具尚未实现，尚未启动新DCU实验。", "",
              "## 重现离线复核", "",
              "解包本轮可信原始文件后运行（读取pt文件，不推理）：", "", "```bash",
              "python tools/analyze_precision_point.py <本轮解包目录> --archive <precision-point-results.tar.gz> --output <新的报告目录>", "```", ""]
    result = {"archive_sha256": archive_sha, "run": args.run.name, "config": config,
              "metadata": read(args.run / "metadata.json"), "control_metadata": read(args.run / "control_metadata.json"),
              "candidate_metadata": read(args.run / "candidate_metadata.json"), "statistics": groups, "summary": summary,
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.run.iterdir()) if p.is_file()}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
