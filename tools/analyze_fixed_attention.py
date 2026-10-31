#!/usr/bin/env python3
"""Recheck fixed Attention captures and compare repeats with their live anchors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from probe_fixed_attention import check_saved, read


def compare(outputs, anchors):
    results = []
    if len(outputs[0]) != len(anchors):
        raise ValueError("Output component count mismatch")
    for i, anchor in enumerate(anchors):
        target = anchor["values"]
        if any(out[i].shape != target.shape or out[i].dtype != target.dtype for out in outputs):
            raise ValueError("Live/replay shape or dtype mismatch")
        deltas = [(out[i].double() - target.double()).abs() for out in outputs]
        results.append({"different_from_live": sum(bool(delta.any()) for delta in deltas),
                        "max_absolute_difference_from_live": max(float(delta.max()) for delta in deltas)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check_saved(args.run)
    meta = read(args.run / "metadata.json")
    config = read(args.run / "config.json")["source_config"]
    saved_summary = read(args.run / "summary.json")
    archive_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    layers, table = {}, []
    varied, anchor_changed, layout_differences = 0, 0, 0
    for layer in meta["layers"]:
        record = torch.load(args.run / f"layer_{layer:02d}.pt", map_location="cpu", weights_only=False)
        anchors = {"pipeline_fp16": record["live_output"], "pipeline_fp32_operand_control": record["control_output"]}
        for dtype, operations in (("fp16", record["live_operations"]), ("fp32", record["control_operations"])):
            for name, operation in zip(("qk", "av"), operations):
                anchors[f"{name}_{dtype}"] = [operation["output"]]
        checked = {}
        for stage, outputs in record["stages"].items():
            comparisons = compare(outputs, anchors[stage])
            existing = saved_summary[str(layer)]["statistics"][stage]
            repeated_difference = any(c["different_from_first"] for c in existing["components"])
            live_difference = any(c["different_from_live"] for c in comparisons)
            varied += repeated_difference
            anchor_changed += live_difference
            checked[stage] = {"repeat_statistics": existing, "live_comparison": comparisons}
            table.append(f"|{layer}|{stage}|{existing['repeats']}|{repeated_difference}|{live_difference}|")
        for original, replay in zip(record["inputs"], record["replay_layout"]):
            if original is not None:
                for key in ("shape", "stride", "storage_offset", "dtype"):
                    layout_differences += original[key] != replay[key]
        def descriptor(t):
            return None if t is None else {k: v for k, v in t.items() if k != "values"}
        layers[str(layer)] = {"module_path": record["module_path"], "inputs": [descriptor(x) for x in record["inputs"]],
                              "replay_layout": record["replay_layout"], "scale_attn": record["scale_attn"],
                              "effective_divisor": record["effective_divisor"], "causal_mask": descriptor(record["causal_mask"]),
                              "causal_mask_all_true": bool(record["causal_mask"]["values"].all()),
                              "masked_bias": record["masked_bias"]["values"].tolist(),
                              "actual_matmul_operands": {mode: [[descriptor(t) for t in op["inputs"]] for op in operations]
                                  for mode, operations in (("fp16", record["live_operations"]), ("fp32", record["control_operations"]))},
                              "stages": checked}
    generation = torch.load(args.run / "generation_capture.pt", map_location="cpu", weights_only=False)
    pos, sample = config["position"], config["sample"]
    z = generation["logits"][pos-1, sample]
    ids = [generation["vocabulary"].index(t) for t in config["pair"]]
    gap = float(z[ids[0]].double() - z[ids[1]].double())
    choice = generation["vocabulary"][generation["allowed_ids"][int(z[generation["allowed_ids"]].argmax())]]
    conclusion = ("本轮选定层的固定操作数回放未观察到重复输出波动。" if varied == 0 else "本轮选定层存在固定操作数回放的重复输出差异，需按表中路径进一步检查。")
    lines = ["# 固定完整B8 Attention操作数：先导复核", "",
             f"原始包SHA256：`{archive_hash}`。本地从原始pt重算保存统计通过；源码提交 `{meta['git_commit']}`。", "",
             f"选定层：{meta['layers']}；每路径预热{meta['warmup']}次、重复{meta['repeats']}次。B{config['load']['batch_size']}/L{config['load']['prefix_tokens']}，生成至第{pos}步，sample_index={sample}。", "",
             f"共{len(table)}条层/路径组合；重复输出出现差异的组合数为{varied}，与对应live anchor不同的组合数为{anchor_changed}。输入重建后的shape/stride/storage_offset/dtype字段不一致数为{layout_differences}。", "",
             "## 逐路径结果", "", "pipeline同时核对输出与返回的注意力权重；matmul核对完整输出。live anchor是实际采集调用的对应结果，FP32控制的anchor来自控制路径自身。", "",
             "|层|路径|重复次数|是否有重复差异|是否与live anchor不同|", "|---|---|---:|---|---|"] + table
    lines += ["", "## 采集时完整生成", "",
              f"固定FP32 Token历史的采集生成在sample{sample}第{pos}步，原始Logits选择{choice}；{config['pair'][0]}−{config['pair'][1]}={gap:.15g}。保存的最终输出仍被强制为参考Token，不能用强制输出当成原始argmax。", "",
              "## dtype、布局与mask", ""]
    for layer, record in layers.items():
        lines += [f"- 层{layer}（{record['module_path']}）：Q/K/V的(shape, stride, dtype)分别为 " +
                  "; ".join(str((p["shape"], p["stride"], p["dtype"])) for p in record["inputs"][:3]) +
                  f"；实际divisor={record['effective_divisor']}；attention_mask={record['inputs'][3]}；head_mask={record['inputs'][4]}；因果mask全部为True：{record['causal_mask_all_true']}。"]
    operand_dtypes = {mode: sorted({operand["dtype"] for layer in layers.values()
                      for operation in layer["actual_matmul_operands"][mode] for operand in operation})
                      for mode in ("fp16", "fp32")}
    lines += ["", f"两次matmul实际记录的操作数dtype集合：{operand_dtypes}。详细shape、stride、storage_offset及指针对齐余数见analysis.json。FP32操作数控制沿用同一组件函数，不是另加载的baseline。", "",
              "## 结论边界", "", "- " + conclusion,
              "- 固定回放的可重复性与完整生成中的E/D变化是不同观测；本轮不能将完整生成的变化直接归因于这些固定输入下的QK或AV调用。",
              "- 仅采样选定层、一个生成位置和一组固定操作数；不能证明全部27层稳定，也不能排除其他输入、分配地址、缓存状态或运行上下文下的变化。指针对256的余数相同仍不代表完整地址或存储别名相同。",
              "- 采集包含Hook、CPU拷贝与同步，回放在采集生成完成后进行；它不证明未观察的原生路径逐位可重复。相同Token历史不保证每次完整生成的Q/K/V或KV数值相同。", "",
              "## 后续优先项", "",
              "比较多次固定FP32 Token历史的完整生成，在第100步逐层记录完整B8 Q/K/V以及层输入/输出的跨次差异，寻找变化最早出现的边界；可先保存摘要与候选层完整张量，避免每轮归档所有KV造成大文件。若扩展本工具覆盖全部层，仍需另做跨次输入比较，不能把单组固定操作数回放当作跨生成一致性证明。尚未启动后续DCU实验。", "",
              "## 重现", "", "```bash",
              "python tools/analyze_fixed_attention.py <本轮解包目录> --archive <fixed-attention-results.tar.gz> --output <报告目录>", "```", ""]
    output = {"archive_sha256": archive_hash, "metadata": meta, "source_config": config, "layers": layers,
              "generation_point": {"position": pos, "sample": sample, "pair": config["pair"], "gap": gap, "choice": choice},
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.run.iterdir()) if p.is_file()}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
