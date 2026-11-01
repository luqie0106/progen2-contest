#!/usr/bin/env python3
"""Offline fixed-input MLP review; all numerical claims derive from current captures."""
import argparse
import json
from pathlib import Path

import torch
from probe_fixed_mlp import check, summary, value_hash
from repeat_precision_point import digest, read


def analyze_outputs(values):
    first = values[0]["values"]
    return {"count": len(values), "unique_output_hashes": len({value_hash(v["values"]) for v in values}),
            "output_sha256": [value_hash(v["values"]) for v in values],
            "different_elements_from_first": [int((v["values"] != first).sum()) for v in values],
            "sample_max_difference_from_first": [[float((v["values"][sample].double()-first[sample].double()).abs().max())
                                                for sample in range(first.shape[0])] for v in values]}


def descriptor(packed):
    return {key: value for key, value in packed.items() if key != "values"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check(args.run)
    snapshot = torch.load(args.run / "snapshot.pt", map_location="cpu", weights_only=False)
    results = torch.load(args.run / "replays.pt", map_location="cpu", weights_only=False)
    meta = read(args.run / "metadata.json")
    stats = summary(snapshot, results)
    archive_sha = digest(args.archive)
    distributions = {"pipeline/"+name: analyze_outputs([row[name] for row in results["pipeline"]])
                     for name in stats["pipeline"]}
    distributions.update({"fixed/"+name: analyze_outputs(values) for name, values in results["operators"].items()})
    lines = ["# 固定实际第0层MLP输入：离线复核", "",
             f"原始包SHA256：`{archive_sha}`。运行目录：`{args.run.name}`；源码提交 `{meta['git_commit']}`。",
             f"设备{meta['device_name']}，Torch {meta['torch']}，HIP {meta['hip']}；原实验scope={meta['scope']}、dtype={meta['dtype']}。MLP真实参数类型见下表，不能用Attention配置误称MLP为FP16。", "",
             "原始snapshot/replays重算检查通过；保存的输入和参数hash与metadata一致，参数前后hash相同。局部回放不使用KV Cache，不做性能计时。", "",
             "## 原始输入与参数", "",
             f"实际MLP入口：`{descriptor(snapshot['input'])}`；内容SHA256 `{snapshot['input_sha256']}`。",
             f"回放入口布局：`{results['replay_input_layout']}`。布局/offset保留不代表原始内存地址或缓存状态相同。", "",
             "|参数|shape|dtype|stride|storage offset|内容SHA256|", "|---|---|---|---|---:|---|"]
    for name, value in snapshot["parameters"].items():
        p = value["tensor"]
        lines.append(f"|{name}|{p['shape']}|{p['dtype']}|{p['stride']}|{p['storage_offset']}|{value['sha256']}|")
    lines += ["", f"模块源码SHA256：`{meta['module_source_sha256']}`；实际激活 `{meta['activation']}`；float32_matmul_precision={meta['float32_matmul_precision']}。", "",
              "## 各阶段重复输出", "",
              "与首次不同的次数不包括首次自身；与live不同是另一指标。unique为整张量内容hash去重，不是变化概率。", "",
              "|路径|阶段|次数|与首次不同|最大差|与live不同|唯一输出数|", "|---|---|---:|---:|---:|---:|---:|"]
    for kind, stage_stats in (("pipeline", stats["pipeline"]), ("fixed", stats["fixed_operators"])):
        for name, row in stage_stats.items():
            unique = distributions[kind+"/"+name]["unique_output_hashes"]
            lines.append(f"|{kind}|{name}|{row['repeats']}|{row['different_from_first']}|{row['max_difference_from_first']:.12g}|{row['different_from_live']}|{unique}|")
    varying_operators = [name for name, row in stats["fixed_operators"].items() if row["different_from_first"]]
    lines += ["", f"整段回放最早跨次变化边界：`{stats['first_varying_pipeline_boundary']}`；独立固定输入后仍变化的调用：`{varying_operators}`。上述结论从本轮数据生成。", "",
              "独立算子输入布局：`" + str(results["operator_input_layouts"]) + "`。独立fc_out固定的是采集时GELU输出，完整B8张量保存在snapshot.live.gelu；回放源码在结束时核对输入值未改变。", "",
              "## fc_out逐次变化", "",
              "|轮次|整段fc_out变化元素数|独立fc_out变化元素数|", "|---|---:|---:|"]
    a, b = distributions["pipeline/fc_out"], distributions["fixed/fc_out"]
    for i, (x, y) in enumerate(zip(a["different_elements_from_first"], b["different_elements_from_first"]), 1):
        lines.append(f"|{i}|{x}|{y}|")
    lines += ["", "## 验收与边界", "",
              "- 固定实际MLP入口、原参数与完整B8的局部稳定性实验已实施；各边界是否稳定以表格为准。独立fc_out变化若存在，说明在固定其输入的局部调用中仍能观察到变化，不依赖本轮回放继续读取历史KV。",
              "- fc_out是含bias的nn.Linear调用。这里仍未区分GEMM、bias融合、输出分配及库内执行细节；未采集实际算法编号、Kernel或归约证据，不命名Split-K。",
              "- 未进行固定MLP输出回注，未证明该变化足以造成最终E/D翻转；也未在完全相同受控扰动下比较FP32/FP16 Attention响应。起源与传播机制仍须分开讨论。",
              "- 第100步之前的历史状态仍未作整体因果排除。未来回注必须同时控制前序KV数值和Token历史。",
              "- 同一模型、单一设备进程内的有限次观察不能估计独立翻转概率。Hook和CPU拷贝影响时序；本轮不作性能或低精度可集成性结论。", "",
              "## 下一步", "",
              ("对表中已复现变化的固定输入算子采集实际设备执行路径证据。保留同样输入/权重/bias、B8、dtype、布局及hash，区分算法/Kernel是否变化，或同一算法本身的执行结果变化。记录库与设备版本；不调整Cast、不尝试替代Kernel，先不做回注。"
               if varying_operators else "固定输入局部回放未复现变化，下一步回到完整生成的实际调用状态、缓存、并发与Hook时序检查，不直接归因GEMM。"), "",
              "## 重现", "", "```bash",
              "python tools/analyze_fixed_mlp.py <本轮解包目录> --archive <fixed-mlp-results.tar.gz> --output <报告目录>", "```", ""]
    result = {"archive_sha256": archive_sha, "metadata": meta, "statistics": stats, "distributions": distributions,
              "input": descriptor(snapshot["input"]), "input_sha256": snapshot["input_sha256"],
              "parameters": {n: {"layout": descriptor(p["tensor"]), "sha256": p["sha256"]} for n,p in snapshot["parameters"].items()},
              "operator_input_layouts": results["operator_input_layouts"],
              "source_sha256": {p.name: digest(p) for p in sorted(args.run.iterdir()) if p.is_file()}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
