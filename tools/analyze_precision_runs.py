#!/usr/bin/env python3
"""Offline B8 analysis using the explicitly selected FP32 reference, no inference."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(row):
    a, b = row["reference"], row["candidate"]
    aid, bid = a["argmax_token_id"], b["argmax_token_id"]
    union = {r["token_id"]: r for r in row["candidate_union"]}
    return {"sample_index": row["sample_index"], "generated_position": row["generated_position"],
            "reference_choice": union[aid]["token"], "candidate_choice": union[bid]["token"],
            "reference_margin": a["margin"], "candidate_margin": b["margin"],
            "reference_pair_gap": union[aid]["reference_logit"] - union[bid]["reference_logit"],
            "candidate_pair_gap": union[aid]["candidate_logit"] - union[bid]["candidate_logit"],
            "allowed_max_absolute_error": row["allowed_max_absolute_error"],
            "comparison": row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    reference = root / "reference/20261031T065304Z-detached-a8_823id"
    refhash = sha(reference / "reference_capture.pt")
    baseline = read(reference / "summary.json")["loads"][0]
    refconfig = read(reference / "config.json")
    baseline_rows = read(reference / "topk_comparison.json")
    baseline_lookup = {(r["sample_index"], r["generated_position"]): r for r in baseline_rows}
    baseline_native = read(reference / "reference_load2_b8_l32_g256_native.json")
    outputs = baseline_native["outputs_by_repeat"][0]
    assert baseline_native["all_repeats_equal"] and baseline["same"] == 2048
    assert outputs == refconfig["loads"][0]["reference_outputs"]
    candidates = []
    for group in ("linear-fp16", "mlp-fp16", "attn-fp16", "linear-bf16", "mlp-bf16", "attn-bf16"):
        paths = list((root / group).glob("*/config.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one run: {group}")
        run = paths[0].parent
        meta = read(run / "metadata.json")
        config = read(run / "config.json")
        assert meta["status"] == "completed"
        assert config["loads"] == refconfig["loads"]
        assert meta["reused_reference"]["capture_sha256"] == refhash == sha(run / "reference_capture.pt")
        scope, dtype = group.split("-")
        solution_meta = read(run / "candidate_metadata.json")["solution_metadata"]
        assert solution_meta["quant_scope"] == scope and solution_meta["quant_dtype"] == dtype
        summary = read(run / "summary.json")["loads"][0]
        assert summary["first_shared_logits_difference_by_sample"] == [1] * 8
        native = read(run / "candidate_load2_b8_l32_g256_native.json")
        recomputed_counts, native_firsts = [], []
        for repeat in native["outputs_by_repeat"]:
            assert len(repeat) == len(outputs) == 8
            assert all(len(a) == len(b) == 256 for a, b in zip(repeat, outputs))
            recomputed_counts.append(sum(x == y for a, b in zip(repeat, outputs) for x, y in zip(a, b)))
            native_firsts.append([next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None) for a, b in zip(repeat, outputs)])
        assert recomputed_counts == native["public_reference_same_by_repeat"]
        assert native["all_repeats_equal"] == all(o == native["outputs_by_repeat"][0] for o in native["outputs_by_repeat"])
        rows = read(run / "topk_comparison.json")
        lookup = {(r["sample_index"], r["generated_position"]): r for r in rows}
        shared_events = [event(lookup[sample, pos]) for sample, pos in enumerate(summary["first_shared_token_divergence_by_sample"]) if pos is not None]
        free_events = read(run / "first_divergence.json")
        candidates.append({"group": group, "run": str(run.relative_to(root)), "summary": summary,
                           "native_counts": recomputed_counts, "native_firsts": native_firsts,
                           "native_stable": native["all_repeats_equal"],
                           "observation": read(run / "candidate_load2_b8_l32_g256_observation.json"),
                           "shared_first_events": shared_events, "free_first_events": free_events,
                           "max_allowed_error": max(r["allowed_max_absolute_error"] for r in rows),
                           "same_position_fp32_control": [event(baseline_lookup[e["sample_index"], e["generated_position"]]) for e in shared_events]})
    result = {"archive_sha256": "0406d67edc2e6def54c5b8f059cfb1ea86a3986a7e1fb059f8cd0deaf573ad15",
              "reference_run": str(reference.relative_to(root)), "reference_capture_sha256": refhash,
              "fp32_max_allowed_error": max(r["allowed_max_absolute_error"] for r in baseline_rows),
              "candidates": candidates,
              "source_sha256": {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}}
    lines = ["# B8 精度定位结果", "", "负载B8/L32/G256；所有生成位置从1开始，sample_index从0开始。仅诊断，不计性能成绩。", "",
             "下载包SHA256：`" + result["archive_sha256"] + "`。8轮保存报告均已在本地由完整Logits/Token重建核验通过。两轮FP32自比较均保留，六组统一复用了065304Z轮的同一份reference_capture.pt，其SHA256为 `" + refhash + "`。", "",
             "## 原生重复与Hook观察", "",
             "三次原生匹配计数已由保存的实际输出重新逐Token计算，与固定FP32输出及公开参考的计数一致；不同于旧实验只有计数可核对。", "",
             "|配置|三次原生匹配数/2048|原生三次完全相同|Hook自由生成匹配数|共享历史首个argmax翻转（sample:位置）|", "|---|---|---|---:|---|"]
    for c in candidates:
        positions = ", ".join(f"{e['sample_index']}:{e['generated_position']}" for e in c["shared_first_events"]) or "无"
        lines.append(f"|{c['group']}|{c['native_counts']}|{c['native_stable']}|{c['summary']['same']}|{positions}|")
    lines += ["", "所有候选在共享历史下首次Logits差异均从第1步出现（包括未翻转Token者）；FP32自比较也从第1步出现微小差异，所以不能以‘首次非零差异’单独判定低精度误差的起点。", "",
              "## 共享历史首次翻转的margin", "",
              "两方margin各为其自身top-1减top-2。pair gap为同一对Token的‘FP32选择减候选选择’，候选pair gap为负才表示该对次序翻转；不假设候选赢家必是FP32的top-2。", "",
              "|配置|sample|位置|FP32→候选|FP32 margin|候选 margin|FP32 pair gap|候选 pair gap|", "|---|---:|---:|---|---:|---:|---:|---:|"]
    for c in candidates:
        for e in c["shared_first_events"]:
            lines.append(f"|{c['group']}|{e['sample_index']}|{e['generated_position']}|{e['reference_choice']}→{e['candidate_choice']}|{e['reference_margin']:.9g}|{e['candidate_margin']:.9g}|{e['reference_pair_gap']:.9g}|{e['candidate_pair_gap']:.9g}|")
    lines += ["", "## 解释与限制", "",
              "- FP32控制：三次原生输出一致、2048/2048，共享历史无argmax翻转；20候选最大误差0.0003662109375。该全局最大值不能与另一位置的最小margin直接比较作因果判断。分析JSON另存每个BF16翻转点上相同位置的FP32控制。",
              "- attention FP16：原生计数[2048,2048,1971]，第3次及Hook自由生成在sample4第100步首次选D而非FP32的E；FP32在此处E-D为+0.0003204345703125，自由捕获E-D为-0.0000152587890625，另一次共享捕获E-D为+0.0001373291015625。共享历史全窗口无翻转。两次捕获的Logits不同，不能把共享路径当作原生第3次的Logits。本轮只对Hook运行捕获Logits，无法直接获得三次原生运行的Logits。",
              "- linear FP16：本轮三次原生及两种Hook路径均未翻转；未复现旧实验的第3次失配，不表示旧实验无效或任意重复都稳定。MLP FP16本轮同样无Token翻转。",
              "- BF16：MLP与attention最早在sample3第7步翻转，FP32 margin约0.01366；linear共享历史最早在sample3第34步翻转，margin约0.06101。分歧不只发生于千分级margin。",
              "- linear BF16的自由路径首次分歧在sample5第48步、sample4第100步；共享路径则在sample3第34步和sample5第48步。两个路径是独立运行，首次位置不同不能归结为同一确定性的精度事件。attention BF16与linear BF16的原生末次输出也与Hook输出不同；来源可能涉及重复运行波动或观察方式，未定位到内核/层级根因。",
              "- MLP BF16三次原生完全相同但均不匹配；这支持该负载本轮‘稳定地产生不同输出’，不支持所有BF16都不稳定。",
              "- 固定Token历史控制了输入序列；它未使候选的隐藏状态、KV值与FP32相同。共享历史Logits差异仍可含沿固定序列累积的数值误差，不等同于当前一步的局部误差。", "",
              "## 下一步", "",
              "优先在固定候选、固定B8输入上重复捕获attention FP16的sample4第100步，保留两边E/D的signed gap，并重复FP32控制。若要区分KV累积与当前步误差，另做固定前缀从头重算（无历史KV复用）或逐层定位。该扩展尚未实现/运行。B4/G512和其他负载仍待独立验证；不据本次B8结论宣称全负载通过。", ""]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
