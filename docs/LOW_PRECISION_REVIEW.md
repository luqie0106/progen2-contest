# 六组低精度实验：离线收尾与后续定位

当前状态：已取得1组baseline、6组候选的原始 result.json、GEMM 探针输出和bench2.log，压缩包SHA256与服务器一致。已完成84次运行记录及35种GEMM形状的离线数值复核，详见 [复核报告](analysis/low-precision-evidence/AUDIT.md) 和 audit.json。后续已从Git取回组件/探针源码及原报告，修订后的本地报告见 [QUANT_COMPONENTS.md](QUANT_COMPONENTS.md)，尚未提交/推送。仍缺原始生成序列，不能声称已独立核验Token匹配计数。未运行DCU。

重现本轮复核：

```powershell
python tools/audit_low_precision_archive.py docs/analysis/low-precision-evidence
```

## 1. 原始证据收集（不运行模型）

在服务器查找候选文件，人工确认六组对应关系，保留路径和目录名：

```bash
cd /root/progen2-contest
git status --short --branch
git rev-parse HEAD
find data -type f \( -name result.json -o -iname '*gemm*' \) -print
```

不要直接把搜索结果当作六组证据。对确认的六组实验目录和探针目录执行 `tar -czf /tmp/low-precision-evidence.tar.gz <明确目录列表>`，再通过现有下载渠道取回。目录列表应同时包含运行日志、配置、metadata、逐次输出（如果保存）、探针源码及输出、对应报告和更正记录。当前 HEAD 仅说明收集时版本；实验版本以当时 metadata 为准。缺失信息明确标为缺失。

本地对取回的文件先保留只读原件，再显式列出六组 result.json：

```powershell
python tools/review_precision_results.py <组1/result.json> <组2/result.json> <组3/result.json> <组4/result.json> <组5/result.json> <组6/result.json> --probe <GEMM输出> --output <新的复核.json>
```

脚本保存 SHA256、逐次耗时、由 same/total 重算的一致率和耗时统计；保持每组、每负载、每次结果，不混入 warmup。支持 public_test 的单次结果和 benchmark 的 runs 列表，未知结构报错，收到真实文件后再适配。脚本记录文件数，不据此认定六组身份；GEMM 原始输出仅建索引，需人工核对 shape、dtype、stride、预热/同步/重复次数和数值误差。

耗时是保存的整次生成墙钟读数，不能从 result.json 重新测量或推导逐 Token 耗时。一致率可由计数重算；只有存在实际生成输出时，才能与固定公开参考重新逐 Token 核对。多个重复的分母不能解释为更多独立样本。报告修订逐条列出“原文、后续更正、原始证据路径、修订结论”；在材料齐备前不替原报告猜测结论。GEMM 微基准不能直接解释端到端收益或确认实际模型使用的内核。

## 2. 精度定位（准备就绪后另约空闲窗口）

本次文件尚未提交/推送，远端拉取不会得到这些修改。先通过现有同步渠道传输 tools/diagnose_precision.py、tools/check_precision_diagnostics.py 和本说明，再确认文件版本；不要覆盖正在运行的候选目录。使用候选的独立固定快照，记录环境变量和 Git 状态。

```bash
cd /root/progen2-contest
git status
git branch --show-current
# 仅在当前工作区/分支适合更新且文件已经推送后拉取；失败时停止处理
# git pull --ff-only origin <已确认的分支>
ls -lh tools/diagnose_precision.py tools/check_precision_diagnostics.py docs/LOW_PRECISION_REVIEW.md
python tools/check_precision_diagnostics.py
# 以下开始占用 DCU，须等约定空闲窗口才执行
python tools/diagnose_precision.py --submission baseline --device cuda:0 --load load1_b1_l32_g256 --max-new-tokens 8
python tools/check_precision_diagnostics.py <上一步实际输出目录>
# 自比较应无 logits/Token 差异；若存在，先调查重复运行稳定性
python tools/diagnose_precision.py --submission <FP16候选快照> --device cuda:0 --load load1_b1_l32_g256 --max-new-tokens 8
python tools/check_precision_diagnostics.py <本轮FP16目录>
python tools/diagnose_precision.py --submission <BF16候选快照> --device cuda:0 --load load1_b1_l32_g256 --max-new-tokens 8
python tools/check_precision_diagnostics.py <本轮BF16目录>
```

短窗口通过后再去掉 load/max-new-tokens 参数，逐个候选覆盖完整公开负载。串行运行，不与 Benchmark/Profiler 或队友任务并发；本说明不预定运行时刻，也不启动 DCU。

summary 增加每样本共享历史下首次全词表 logits 精确不等、首次20候选 logits 精确不等、首次候选 argmax 不同的位置（从1开始，无差异为 null）。共享历史 token 判断使用捕获的原始 logits，不能使用被强制回 FP32 的 tokens。精确不等是数值差异的定位标志，不等同于有意义的误差阈值。

从 topk_comparison.json 取上述位置及自由生成首次 Token 分歧位置，对照两方 top-1/top-2、margin、FP32 所选 Token 的候选排名和 logit delta。自由生成分歧之后只用共享历史对照解释精度影响。完整词表和20候选误差分开记录；小 margin 与 Token 翻转的关联不是内核或某一层的因果证明。底层层级定位仍需后续工具。

默认每个候选各运行一次新的 FP32 参考。新增 `--reference-run <固定参考目录>` 后，复用该目录内的FP32捕获文件，核验输入、资源路径、设备与参考实现路径一致，并记录捕获SHA256及来源元数据；Torch/HIP/设备名也须与本轮候选相同。这保证跨候选使用同一份保存的FP32历史；不证明该参考在所有重复运行中确定。仅复用可信的本轮文件；资源路径相同不代表权重内容相同，须由操作者确认固定资源未变。

## B8重复失配的专用步骤

仅在空闲窗口、脚本已同步且候选源码/配置确认之后执行。下面第一条先创建完整B8参考，自比较离线检查通过后，把实际目录填入后两条。不要用8 Token参考配256 Token候选。

```bash
cd /root/progen2-contest
git status --short --branch
git rev-parse HEAD
ls -lh tools/diagnose_precision.py tools/check_precision_diagnostics.py
python tools/check_precision_diagnostics.py
python tools/diagnose_precision.py --submission baseline --device cuda:0 --load load2_b8_l32_g256 --native-warmup 2 --native-repeats 3
python tools/check_precision_diagnostics.py <完整B8参考目录>
# 这里是通用快照示例；实际quant_components六组环境变量命令见文末
python tools/diagnose_precision.py --submission <已确认的linear-FP16候选> --device cuda:0 --load load2_b8_l32_g256 --native-warmup 2 --native-repeats 3 --reference-run <完整B8参考目录>
python tools/check_precision_diagnostics.py <本轮实际候选目录>
python tools/diagnose_precision.py --submission <已确认的attention-FP16候选> --device cuda:0 --load load2_b8_l32_g256 --native-warmup 2 --native-repeats 3 --reference-run <同一完整B8参考目录>
python tools/check_precision_diagnostics.py <本轮实际候选目录>
```

新增 `candidate_<load_id>_native.json` 保存同一模型进程内、Hook之前三次原生生成的实际序列、逐次公开参考匹配数和跨次是否一致。观察结果仍不用于计时；虽然预热次数和重复次数对齐原实验，但CPU同步、后续捕获及进程环境可能影响行为，不能保证复现第三次失配。

候选原生输出与Hook输出不同时，保存 `candidate_<load_id>_observation.json` 标记，不归因为精度或Hook；每次Hook捕获仍验证真实输出与原始logits argmax相符。FP32参考出现原生/Hook或跨次输出不一致则失败。离线check脚本重建的summary/Top-K仍针对Hook捕获，native文件是另存的原生序列证据。

已通过7890代理取回远端 `feat/quant-components`（读取时HEAD为31cc2df），确认quant_components、GEMM探针及原实验提交3bc676e9一致，已归档 `analysis/low-precision-evidence/quant-source-3bc676e9.zip`。候选继承未改的baseline生成逻辑，暴露model/allowed_ids/tokenizer，静态检查符合Hook适配要求；真实DCU兼容性仍待验证。线性scope只改qkv_proj/out_proj；mlp只改fc_in/fc_out（含bias），GELU保持FP32；attn改两个matmul操作数并返回FP32输出，softmax在FP32上计算。将低精度matmul输出转FP32不证明内部累加类型。

### 已确认的六组启动参数

以下在同一终端串行执行。先按本文件开头检查工作区和脚本同步状态；本地新工具尚未推送，单纯git pull不会同步它们。参考自比较结束后，必须将其打印的实际目录填给REF；这里不自动挑选旧目录。

```bash
cd /root/progen2-contest
git status --short --branch
git rev-parse HEAD
ls -lh quant_components/solution.py quant_components/core.py tools/diagnose_precision.py tools/check_precision_diagnostics.py
python tools/check_precision_diagnostics.py
PROGEN_QUANT_SCOPE=none PROGEN_QUANT_DTYPE=fp16 \
python tools/diagnose_precision.py --submission baseline --device cuda:0 \
  --load load2_b8_l32_g256 --native-warmup 2 --native-repeats 3
# 用上一步打印的实际目录替换，先通过自比较离线检查并确认summary无分歧
REF='/填写本轮完整B8参考目录'
python tools/check_precision_diagnostics.py "$REF"
for scope in linear mlp attn; do
  for dtype in fp16 bf16; do
    PROGEN_QUANT_SCOPE="$scope" PROGEN_QUANT_DTYPE="$dtype" \
    python tools/diagnose_precision.py --submission quant_components --device cuda:0 \
      --load load2_b8_l32_g256 --native-warmup 2 --native-repeats 3 \
      --reference-run "$REF" --output-root "data/precision-diagnostics/$scope-$dtype" || break 2
    # 对每轮打印的实际目录执行check_precision_diagnostics.py；失败先停下来调查
  done
done
```

该循环仅覆盖优先B8负载。B4/G512以及其他完整负载后续分别创建输入匹配的参考再复用。候选原生/Hook不同时不可直接把Hook的首次位置当成三次原生失配的位置；必须结合保存的实际序列分别解释。
