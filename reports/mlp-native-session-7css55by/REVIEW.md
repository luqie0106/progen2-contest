# Native FP32 MLP GEMM：session-7css55by 独立审查

审查日期：2026-11-01。

## 结论

**本轮支持部分 Linear 算子和小 M 的 MLP 调用有收益，不支持完整模型加速或合并。两个完整 plan 均未通过 Gate2；不能将此推广为所有 native GEMM 路线都无效。**

建议保留实验与失败证据，不合并当前 plan。若继续，优先提出一个新的、预先固定的 decode-only plan（M=1/4/8），并重新独立验收；不能事后删除失败案例就宣布原 Gate2 通过。完整生成前还必须调查 fc_out 重复执行不逐 bit 一致的现象。

## 1. 审查对象与数据保存范围

- 实验分支：`exp/mlp-fp32-gemm-native`。
- 实验提交：`d50eb49f7388d1c8a8d1173a7368a3eb58f41e0b`。
- 实验基点：`8a0d526b5f7ce49a30736d05c841aee093e30c01`。
- 收到的原始归档：`data/session-7css55by.all.tar.gz`。
- 归档 SHA256：`51cd4e8541a4cfa709383c23ddb248d840c72ffa7602d6c06a15d9956ec78071`。
- 本报告与原始证据提交在实验分支 `exp/mlp-fp32-gemm-native`，不代表接受该优化或将其合入 integration。先前误提交到 integration 的内容已撤销。

经用户确认，仅将原始 JSON、日志及原实验报告入库，保存在 [`raw/`](raw/)，共 19 个文件，内容未经改写。`raw/REPORT.md` 和 `raw/review.json` 是实验脚本生成的原始结论，**不是本独立审查报告**。逐文件大小与哈希、归档身份、排除说明见 [`provenance.json`](provenance.json)。

大型 `real-calls.pt` 未入库，仍包含在本地原始归档内。因此本目录是统计/日志证据包，**不是可独立重放张量实验的完整数据包**。`raw/evidence-index.json` 保留原始内容，其中张量条目在本入库子集中预期缺失，不应据此宣称完整包校验通过。

## 2. 环境与实际执行范围

环境记录为 Python 3.10.16、Torch 2.4.1、HIP 6.1.25065、DTK 25.04，设备为 BW/gfx936。TF32 关闭，matmul precision 为 highest，TunableOp 的 enabled/tuning 均关闭。

筛选实现为 rocBLAS SGEMM 和枚举的 gemm_ex solution index，明确排除 8880。hipBLAS 与 hipBLASLt 仅作能力盘点，未实现并筛选它们的候选；不能说所有原生后端已经穷尽。

真实输入来自 `qkv_fp32_optimized` 的四负载两 Token 调用：

- 27 层共记录 432 次 Linear 调用元数据。
- 保存 0/13/26 层，共 48 组 Linear 输入。
- 实际 M 为 1、4、8、32、128、256、2048。
- 捕获路径的两 Token 输出均与参考相同。

这只是默认路径短调用的捕获校验，不是 native candidate 的完整 Token 验收。

主要证据：`raw/environment.json`、`raw/manifest.json`、`raw/capture.json`、`raw/capture-outputs.json`、`raw/semantics.json`、`raw/candidate-inventory.json`。

## 3. 算子筛选结果

`raw/operator-results.json` 包含 2,128 个候选/问题组合，保存的数值筛选全部通过，共 7,296 次上下文比较。筛选容差为 rtol=1e-4、atol=1e-5，不等价于模型 Token 验收。

28 次独立 8-block confirmation 中有 20 次通过稳定收益门槛。通过候选的 Linear 调用墙钟改善约 0.58%–1.56%，节省约 0.5–2.5 微秒/次。Gate1=true。

| 角色 | 通过的 M | 未通过独立收益确认的 M |
| --- | --- | --- |
| fc_in | 1、4、8、32、128 | 256、2048 |
| fc_out | 1、4、8、32、256 | 128、2048 |

计时包含主机调用、输出分配、bias 初始化、stream/setup 及最终同步，不是裸 Kernel 时间。pilot 每候选 4 个 ABBA block，按均值/中位数筛选，最多两个候选进入 8-block 独立确认。这里的“独立”指不同计时样本，并非独立进程或跨运行复现。

## 4. MLP Gate2：失败位置明确，不是数值筛选失败

两个 plan 都完成 24 个案例：3 层 × 4 负载 × prefill/decode。两者各有 15 个稳定获益案例，数值筛选均为 24/24 通过，但整体 passed=false。

表中范围是三个被测层的均值改善百分比；正数表示 B 比 A 快。

| 场景 | M | Plan 0 | Plan 1 | 判定 |
| --- | ---: | ---: | ---: | --- |
| load1 prefill | 32 | 10.38%–10.53% | 10.55%–10.84% | 各层稳定通过 |
| 四负载 decode | 1/4/8 | 10.31%–11.93% | 10.27%–12.06% | 各层稳定通过 |
| load2 prefill | 256 | −0.18%～0.46% | −0.72%～0.23% | 各层未通过稳定收益门槛 |
| load3 prefill | 128 | 0.06%–1.04% | −0.31%～0.42% | 各层未通过稳定收益门槛 |
| load4 prefill | 2048 | 0.03%–0.10% | −0.15%～0.10% | ATen 路由，均未回退超过 1% |

Gate2 要求每个发生替换的 M 在每层/上下文都稳定获益，未改动 M 则不能发生超过 1% 的均值回退。因此 M=128/256 的 prefill 足以使两个 plan 失败。Plan 1 的 load2 第 26 层回退约 0.72%，节省时间 95% bootstrap 区间为 [−5.3824, −0.4172] 微秒，不能统一称为“仅噪声”。

主要证据：`raw/mlp-results.json`、`raw/gate1.json`、`raw/gate2.json`、实验提交的 `tools/mlp_native_screen.py::mlp_gate`。

## 5. 数值与重复性风险（高优先级）

### 5.1 fc_out 的所有保存重复执行检查均不逐 bit 相同

- fc_in：3,648 次上下文比较的 `repeat_bitwise_equal` 均为 true。
- fc_out：3,648 次上下文比较的 `repeat_bitwise_equal` 均为 false。
- 两次输出分别与参考的容差比较仍通过；全部算子比较的最大绝对误差为 4.57763671875e-05。

实现将重复 bitwise 状态记录下来，但通过条件只要求两次输出各自对参考 allclose。`repeat_comparison` 比较的是参考与第二次输出，**并非两次输出之间的误差**，不能用它量化重复间误差。

`native.cpp` 设置 `rocblas_atomics_allowed`，但本轮证据不足以证明重复性差异由它导致。需要同输入、同权重、同路径重复执行对照，检查默认 ATen、native 默认 SGEMM、固定 solution 的输出及差异，不能直接作根因归属。

### 5.2 MLP 容差通过不等于 bitwise 或 Token 通过

Plan 0/1 的 MLP 最大绝对误差分别为 1.52587890625e-05 和 3.0517578125e-05，全部案例通过容差，但没有案例逐 bit 相同。M=2048 的路由虽标记未改动，其 MLP 输出对照也不是逐 bit 相同，因此不能将所有差异单独归因于 native 实现。

完整生成未执行，尚不清楚这些差异是否会影响自回归 Token。

## 6. 性能解释边界（中优先级）

单 Linear 的独立收益约 1%，串联 MLP 的小 M 收益约 10%–12%，这不是自动矛盾。串联调用与独立分量的主机提交、同步、排队和重叠条件不同。

但本轮没有设备时间线或可靠 Kernel 归因证据，不能将 MLP 调用墙钟改善写成“GEMM Kernel 加速 10%”，也不能确定收益来自具体 setup 或 launch 瓶颈。独立测得的 fc_in/GELU/fc_out、wrapper control、setup diagnostic 时间不能相加作为 MLP 墙钟分解。

只覆盖开头两步捕获输入及 0/13/26 层，并未覆盖所有层和后续 decode 上下文。单进程局部 ABBA 不能替代跨进程完整 Benchmark。

## 7. 完整模型验证：NOT_RUN

Gate2=false、plan=null，未进入 candidate 完整模型数值和性能阶段。不存在 numerical-A/B 或 A1/B1/B2/A2 完整生成产物。

因此本轮没有 native candidate 的完整 Token 一致率、四负载 Benchmark 时间或模型加速比。默认路径捕获的两 Token 一致不能作为 candidate 验收。

## 8. 原报告与审查工具问题

1. `raw/REPORT.md` 第 9 节固定写“Gate1/2……均获益”和“完整模型仅两个进程配对”。本轮 Gate2 明确失败且模型未运行，这两句不适用于本轮。应按实际执行状态生成描述。
2. 第 10 节“放弃该候选”没有区分当前两个完整 plan 与所有 native 路线。建议改为“拒绝当前 plan；保留小 M 路线作为新实验假设”。
3. `tools/review_mlp_native.py` 使用字典精确相等检查重算统计。本地不同 Python 环境下部分 stdev/cv 出现约 1e-16 的末位差异，会产生误报。应为浮点字段使用明确的小容差，布尔、计数、路由及原始数据身份仍严格比较。本审查没有修改该脚本。

## 9. 离线核对结果与限制

对收到的完整归档解包后核对：

- 原始 evidence-index 的 19 个文件哈希全部匹配（含 real-calls.pt）。
- Gate2 引用的证据哈希全部匹配。
- 166 个源文件哈希全部与实验提交 d50eb49 匹配。
- 运行前后 commit、git_status、sources 字段一致；不宣称两个 identity 对象全部相同，后置对象未重复记录 branch/base_commit。
- 重算 2,204 组统计（2,128 pilot + 28 confirmation + 48 MLP），绝对/相对容差 1e-12 内全部一致，未发现影响稳定收益布尔判断的差异。
- 原始 review 的 audit.errors 为空；本独立审查另行指出其覆盖边界和文案问题。

以上是本地 JSON/日志/哈希及代码审查，不是重新运行真实 DCU。没有本地硬件复测，没有完整 Benchmark 回归，没有反序列化或重算张量数值；张量仅校验 SHA256。报告中的数值正确性结论均来自原始硬件实验记录。

## 10. 后续建议

1. 拒绝当前两个 plan 的合并，保留原始失败案例。
2. 先做 fc_out 重复性及默认路径对照，补齐 reference-vs-reference 和 candidate-vs-candidate 的误差与 Token 风险证据。
3. 如继续，预声明新的 decode-only M=1/4/8 方案，prefill 维持原路径，并在全覆盖 MLP 上重新独立验证 wrapper 开销和数值；旧结果仅用于提出假设。
4. 新方案通过门槛后，再单独进行 candidate 完整生成 Token 校验及原有 warmup=3/repeat=5 的完整四负载配对测试。不得更改基线 FP32、generate 接口、计时或一致率规则。
5. 更新报告生成逻辑，使 NOT_RUN、Gate2 失败、重复性及候选覆盖范围直接可见。本次提交只保存审查与证据，不实施这些代码改动。
