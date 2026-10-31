#!/usr/bin/env python3
"""Validate and summarize the attention FP16 repeated E/D decision captures."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from repeat_precision_point import check_saved, read


def compute_statistics(summary):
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
    return groups


def render_report(summary, config, groups, archive_sha, run_name, candidate_metadata):
    """All observation-dependent claims come from the current summary/statistics."""
    rows = summary["observations"]
    position, sample = summary["position"], summary["sample_index"]
    matching = sum(r["whole_batch_history_matches_fp32_at_point"] for r in rows)
    lines = [f"# Attention FP16第{position}步重复定位复核", "",
             f"原始包SHA256：`{archive_sha}`。运行目录：`{run_name}`。", "",
             f"共{len(rows)}次捕获，B{config['load']['batch_size']}/L{config['load']['prefix_tokens']}；sample_index={sample}，生成位置从1开始。",
             f"第{position}步之前整个batch的Token历史与FP32相同的捕获数：{matching}/{len(rows)}。", "",
             "## E−D差值与实际赢家", "",
             "|角色/路径|最小E−D|最大E−D|峰峰差|全部赢家计数|负差值次数|同分次数|",
             "|---|---:|---:|---:|---|---:|---:|"]
    lookup_groups = {(g["role"], g["mode"]): g for g in groups}
    for g in groups:
        winners = ", ".join(f"{token}={count}" for token, count in sorted(g["winners"].items()))
        lines.append(f"|{g['role']}/{g['mode']}|{g['gap_min']:.12g}|{g['gap_max']:.12g}|{g['gap_range']:.12g}|{winners}|{g['negative']}/{g['n']}|{g['zero']}|")
    for role, label in (("control", "FP32控制"), ("candidate", "FP16候选")):
        selected = [r for r in rows if r["role"] == role]
        winners = Counter(r["comparison"]["candidate"]["topk"][0]["token"] for r in selected)
        divergent = sum(any(p is not None for p in r["first_raw_argmax_difference_by_sample"]) for r in selected)
        lines += ["", f"{label}：共{len(selected)}次，实际赢家计数{dict(winners)}；窗口内至少有一次原始argmax分歧的捕获数为{divergent}/{len(selected)}。"]
        for mode in ("shared", "free"):
            g = lookup_groups[role, mode]
            lines.append(f"{label}/{mode}实际选D：{g['winners'].get('D', 0)}/{g['n']}次。")
    sites = Counter((i, p) for r in rows if r["role"] == "candidate"
                    for i, p in enumerate(r["first_raw_argmax_difference_by_sample"]) if p is not None)
    lines += ["", f"候选各样本首次分歧位置及出现次数（sample, position）：{dict(sites)}。", "",
              "## 逐轮差值", "", f"奇数轮shared先执行，偶数轮free先执行；每角色加载一次模型，配置预热{config['warmup']}次。", "",
              "|轮次|FP32 shared|FP32 free|FP16 shared|FP16 free|", "|---|---:|---:|---:|---:|"]
    lookup = {(r["role"], r["mode"], r["repeat"]): r for r in rows}
    for repeat in sorted({r["repeat"] for r in rows}):
        values = [lookup[role, mode, repeat]["signed_pair_gap"] for role, mode in
                  (("control", "shared"), ("control", "free"), ("candidate", "shared"), ("candidate", "free"))]
        lines.append("|" + str(repeat) + "|" + "|".join(f"{v:.12g}" for v in values) + "|")
    control, candidate = lookup_groups["control", "shared"], lookup_groups["candidate", "shared"]
    ratio = (f"约{candidate['gap_range']/control['gap_range']:.12g}倍" if control["gap_range"] else "控制峰峰差为零，比例未定义")
    shared = [r for r in rows if r["role"] == "candidate" and r["mode"] == "shared"]
    same = [r for r in shared if r["whole_batch_history_matches_fp32_at_point"]]
    choices = {r["comparison"]["candidate"]["argmax_token_id"] for r in same}
    conclusion = ("固定整个batch的Token历史后，本轮候选的实际赢家仍发生运行间变化。"
                  if len(choices) > 1 else "本轮固定整个batch的Token历史的捕获未观察到多个实际赢家；不能据本轮声称排序发生运行间翻转。")
    lines += ["", "## 结论边界", "", "- " + conclusion,
              f"- 共享路径E-D峰峰差：FP32={control['gap_range']:.12g}，FP16={candidate['gap_range']:.12g}；{ratio}。这是本轮范围对比，不是误差界、显著性检验或根因证明。",
              "- 上述次数是本轮观测，不是独立翻转概率；控制和候选在独立进程、不同时间段串行运行，没有角色间ABBA控制。",
              "- 同一Token历史不保证同一隐藏状态/KV数值，尚不能区分历史累积与当前步计算的贡献。",
              f"- 候选metadata：{candidate_metadata.get('solution_metadata')}。",
              f"- Logits证据来自Hook捕获，不能证明Hook对原生路径无影响；{position}步窗口不替代完整负载验收。", "",
              "## 下一步受控实验", "",
              "固定完整B8的逐层Q/K/V和mask，保留dtype、shape、stride、storage_offset、scale，再重复Attention与两次matmul。相同输入下输出变化仍不能单独确认某个内核原因；无变化也不排除历史数值累积。", "",
              "## 重现离线复核", "", "```bash",
              "python tools/analyze_precision_point.py <本轮解包目录> --archive <precision-point-results.tar.gz> --output <报告目录>", "```", ""]
    return lines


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
    candidate_metadata = read(args.run / "candidate_metadata.json")
    identity = candidate_metadata.get("solution_metadata", {})
    if identity.get("quant_scope") != "attn" or identity.get("quant_dtype") != "fp16":
        raise ValueError("This report requires the attention FP16 candidate")
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    groups = compute_statistics(summary)
    lines = render_report(summary, config, groups, archive_sha, args.run.name,
                          candidate_metadata)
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
