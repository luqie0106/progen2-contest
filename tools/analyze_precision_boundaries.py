#!/usr/bin/env python3
"""Offline report of cross-generation boundary differences, derived from saved tensors."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from repeat_precision_point import digest, read
from trace_precision_boundaries import build_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = read(args.run / "metadata.json")
    summary = build_summary(args.run)
    if meta["status"] != "completed" or summary != read(args.run / "summary.json"):
        raise ValueError("Incomplete run or summary mismatch")
    config = read(args.run / "config.json")
    old = config["source_config"]
    if old["pair"] != ["E", "D"]:
        raise ValueError("This report is scoped to the E/D decision pair")
    archive_hash = digest(args.archive)
    lines = ["# 跨次完整生成的层边界复核", "",
             f"原始包SHA256：`{archive_hash}`。运行目录：`{args.run.name}`；源码提交 `{meta['git_commit']}`。",
             f"共{len(summary)}轮原始张量重算摘要通过。负载B{old['load']['batch_size']}/L{old['load']['prefix_tokens']}，生成至第{old['position']}步，观察sample_index={old['sample']}。所有轮次使用同一FP32 Token历史。", "",
             "## 最早记录变化与最终选择", "",
             "每角色分别以其第1轮作比较基准；第1轮无变化是定义，不是独立的稳定性验证。", "",
             "|角色|轮次|首次变化边界|E−D|赢家|布局变化边界数|mask/scale状态变化项数|", "|---|---:|---|---:|---|---:|---:|"]
    for row in summary:
        lines.append(f"|{row['role']}|{row['repeat']}|{row['first_changed_boundary']}|{row['signed_pair_gap']:.12g}|{row['winner']}|{sum(x['layout_changed'] for x in row['comparisons'])}|{len(row['attention_state_changes'])}|")
    lines += ["", "## 第0层原始张量复核", "",
              "该层归一化输出在源码中供Attention与MLP共用。本轮保存了归一化输出，未单独保存MLP调用入口；因此这里不把它标成直接测量的MLP入口。", "",
              "|角色/轮次|归一化输出最大差|Attention输出最大差|MLP输出变化元素数|MLP输出最大差|block输出最大差|", "|---|---:|---:|---:|---:|---:|"]
    details = []
    for role in ("control", "candidate"):
        first = torch.load(args.run / f"{role}_001.pt", map_location="cpu", weights_only=False)
        for repeat in range(1, config["repeats"]+1):
            path = args.run / f"{role}_{repeat:03d}.pt"
            current = first if repeat == 1 else torch.load(path, map_location="cpu", weights_only=False)
            row = next(r for r in summary if r["role"] == role and r["repeat"] == repeat)
            indexed = {r["boundary"]: r for r in row["comparisons"]}
            fields = ("normalized", "attention_output", "mlp_output", "output")
            values = [indexed["layer_00/"+f] for f in fields]
            lines.append(f"|{role}/{repeat}|{values[0]['max_absolute_difference']:.12g}|{values[1]['max_absolute_difference']:.12g}|{values[2]['different_elements']}|{values[2]['max_absolute_difference']:.12g}|{values[3]['max_absolute_difference']:.12g}|")
            points = {}
            for name in ("layer_00/normalized", "layer_00/query", "layer_00/key", "layer_00/value", "layer_00/attention_output",
                         "layer_00/mlp_output", "layer_00/output", "layer_01/attention_output", "layer_26/output", "final_norm", "lm_head"):
                if name not in first["fields"]:
                    continue
                a = first["fields"][name]["values"][old["sample"]]
                b = current["fields"][name]["values"][old["sample"]]
                delta = (b.double()-a.double()).abs()
                points[name] = {"sample_index": old["sample"], "different_elements": int((a != b).sum()),
                                "max_absolute_difference": float(delta.max())}
            details.append({"role": role, "repeat": repeat, "sample_details": points})
            if repeat != 1:
                del current
        del first
    lines += ["", "## 早期传播观测", "", "以下为每角色相对自身第1轮的完整B8最大差，不是FP16对FP32的直接误差，也不能当作同一扰动的放大倍数。", "",
              "|角色/轮次|第1层Attention输出最大差|第26层block输出最大差|lm_head输出最大差|", "|---|---:|---:|---:|"]
    for row in summary:
        indexed = {r["boundary"]: r for r in row["comparisons"]}
        numbers = [indexed.get(name, {}).get("max_absolute_difference") for name in ("layer_01/attention_output", "layer_26/output", "lm_head")]
        lines.append(f"|{row['role']}/{row['repeat']}|" + "|".join("n/a" if v is None else f"{v:.12g}" for v in numbers) + "|")
    first_changes = Counter(row["first_changed_boundary"] for row in summary if row["repeat"] != 1)
    winner_text = {role: dict(Counter(r["winner"] for r in summary if r["role"] == role)) for role in ("control", "candidate")}
    next_step = ("固定第0层实际MLP入口、完整B8和布局，重复MLP整段及fc_in→GELU→fc_out；记录参数hash与实际输入/输出。先判别是否能在固定输入下重现数值变化，再考虑将该MLP输出固定回注到重复生成中，检验它对下游E/D变化的贡献。"
                 if first_changes.get("layer_00/mlp_output", 0) else
                 "根据本轮实际首次变化边界制定固定输入的局部重复实验；若没有观察到变化，先增加匹配条件下的重复观测，不自动指定MLP为定位目标。")
    lines += ["", "## 结论边界", "",
              f"- 非基准轮次的首次变化边界计数：{dict(first_changes)}；实际赢家计数：{winner_text}。以上文字由本轮统计生成。",
              "- 本轮支持将进一步检查收窄到最早变化边界附近。若第0层归一化与Attention支路相同而MLP输出变化，可优先在实际MLP入口做定点捕获，再拆分fc_in、GELU、fc_out检查；本轮尚未记录这些内部边界，不能认定其中某个GEMM、激活、split-K或硬件是根因。",
              "- 后续层的完整K/V含此前步骤缓存。第100步的观测顺序不是整个生成过程的时间起点，也不能排除第100步之前的数值变化。本轮只在第100步采集全部层。",
              "- 本轮没有将MLP输出固定回注后检查E/D是否恢复，因此尚未证明首个观测差异足以导致最终翻转。跨角色结果还混有候选精度差异与不同进程/时段。",
              "- 所有观察保留完整B8及dtype/stride/storage_offset和mask/scale；Hook与CPU拷贝会改变运行时序，不证明未观察的原生路径行为相同。三轮观测不用于估计独立翻转概率或性能。", "",
              "## 下一步", "",
              next_step + "新DCU实验尚未启动。", "",
              "## 重现", "", "```bash",
              "python tools/analyze_precision_boundaries.py <本轮解包目录> --archive <precision-boundary-results.tar.gz> --output <报告目录>", "```", ""]
    result = {"archive_sha256": archive_hash, "metadata": meta, "config": config, "summary": summary,
              "sample_details": details,
              "role_metadata": {role: read(args.run / f"{role}_metadata.json") for role in ("control", "candidate")},
              "source_sha256": {p.name: digest(p) for p in sorted(args.run.iterdir()) if p.is_file()}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
