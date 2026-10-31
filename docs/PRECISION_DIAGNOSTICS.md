# 精度诊断（不计时）

`tools/diagnose_precision.py` 独立于 `public_test.py`、Benchmark 和 Profiler；不修改基线或优化分支。默认比较 `baseline` 与自身，默认覆盖所选负载的全部生成 Token。不同实现分别在子进程中加载，避免同时占用两份模型显存，以及 `models` 模块导入相互污染。

脚本依次执行：

1. 运行原生、无 Hook 的 `generate()`；再观察实际模型的每次 forward，验证观察所得完整输出与原生输出一致。FP32 基线的参数类型必须全部为 FP32。
2. 候选实现自由生成，与本轮 FP32 自由生成逐 Token 比较，记录每条样本的首次分歧。另存 FP32 与公开参考结果的匹配数；两者不可混为一个一致率。
3. 候选实现再次生成，每一步捕获其原始 Logits 后，仅将返回给选择逻辑的 Logits 替换为强制选择 FP32 Token 的值。因此后续模型和 KV 计算使用 FP32 历史，捕获的原始 Logits 用于共享前缀比较。脚本核验最终生成结果确实等于强制序列。

所有操作均在计时外，包含额外推理和每步 CPU 同步，不得用于性能评分。短窗口只证明该窗口的行为；正式性能和完整一致率仍按现有 Benchmark 规则验收。

## 当前支持范围

实现需暴露 `Solution.model`（支持 PyTorch forward hook）、`Solution.allowed_ids` 和 `Solution.tokenizer`，且每生成一步恰好调用一次顶层模型，返回带可写 `logits` 的对象。选择应为按基线顺序的 20 种氨基酸贪心 Argmax。绕过顶层模型、图内完整生成、投机解码或不使用返回 Logits 的实现需后续显式适配；脚本不静默降级为另一个生成路径。当前不修改任何 feat 分支，也不声称这些分支已通过兼容性验证。

## 服务器使用

先在 main 做完整 FP32 自比较；如需快速检查，可在运行命令末尾加 `--load load1_b1_l32_g256 --max-new-tokens 8`。删除这两个参数可覆盖全部公开负载。

```bash
cd /root/progen2-contest
# 预期 main、工作区干净；否则先根据实际状态处理
git status
git branch --show-current
git pull --ff-only origin main
ls -lh tools/diagnose_precision.py tools/check_precision_diagnostics.py docs/PRECISION_DIAGNOSTICS.md
python tools/check_precision_diagnostics.py
python tools/diagnose_precision.py --submission baseline --device cuda:0
# 使用上一步实际打印的目录，不自动选取旧结果
python tools/check_precision_diagnostics.py data/precision-diagnostics/<本轮实际目录>
```

后续候选放在单独的 solution 目录后，使用 `--submission /path/to/implementation`；不需要改 Benchmark 或基线。`--assets`、`--cases` 可指定其他资源和输入文件；`--top-k` 默认为 10，`--cosine` 可选。每次输出新目录，不覆盖历史结果。

## 输出和口径

- `summary.json`：完整窗口自由生成的 same/total/一致率、每样本首次分歧（无分歧为 null），以及本轮 FP32 对公开参考的匹配数。`all_exact` 仅指本轮候选对 FP32 自由生成一致。
- `first_divergence.json`：每条分歧样本首次位置，分歧前的生成 Token ID，及该位置自由生成/共享历史两种比较的 Top-K、Margin、排名和误差。输入前缀保存在 `config.json`。无分歧时为空数组。
- `topk_comparison.json`：每条样本、每个生成位置的共享历史诊断。不会把首次分歧之后的自由生成 Logits 差异解释为单纯精度误差。
- `reference_capture.pt`、`candidate_capture.pt`：CPU FP32 格式的完整词表 Logits、Token ID、词表和输出，可用于离线复核。候选低精度 Logits 转 FP32 保存，不增加其原有精度。文件由本地脚本生成；只对可信的本轮文件运行离线检查。
- `config.json`、`metadata.json`、`reference_metadata.json`、`candidate_metadata.json`：输入、路径、Git 版本和工作区状态、是否完整负载、完成状态、Torch/HIP/设备和模型参数类型。

Top-K 与 Margin 均限制在真正参加选择的 20 个氨基酸上；全词表 Max/Mean Absolute Error 包括不参与选择的 Token，同时另列 20 个候选的误差。Top-K 同分时按基线 allowed_ids 顺序排序，Argmax 也按该顺序选择。排名为 `1 + 严格大于目标分数的 Token 数`，同时给出基线所选 Token 的候选集排名、全词表排名及 Logit。候选并集额外保证包含 FP32 与候选的选择，即使它们掉出另一方 Top-K，也显示两方 Logit 和差值。Cosine 在零范数时为 null；非有限 Logits 直接失败。

`generated_position` 从 1 开始；`sample_index` 和输入序列的 `input_position` 从 0 开始。不同样本各自记录首次分歧。全层 Hidden States/QKV 定位暂未实现，不生成空的层误差报告。

离线检查重新由保存的完整 Logits/Token 构建三个报告并逐项比对；通过只代表保存数据与报告一致，不代表真实模型正确性或完整 Benchmark 通过。本地检查使用轻量模型驱动未修改的基线 `generate()`，覆盖共享前缀、首次分歧、Top-K 外目标、非候选词表误差、同分、非有限值和 Hook 清理；真实 ProGen2/DCU 仍需服务器运行。

## 本实验分支补充

工具来源为 bcda80ae3027d5a177476cbc3586f386bbf147e5 的独立文件检出。
`--reference` 可指定原 RoPE+SDPA 对照（默认仍为 baseline，参考参数必须 FP32）；
每位置新增 `torch_equal` 与 `max_relative_error`，分母为 max(abs(reference),1e-12)。
生成相同但 logits 不同的情况仍出现在 topk_comparison.json 中。
本实验请使用 [ROPE_EXPANDED_CACHE.md](ROPE_EXPANDED_CACHE.md) 的分支同步和完整命令，
上面的 main 自比较命令是原工具的用法记录，不是要求把本实验合并到 main。
