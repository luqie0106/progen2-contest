# FP32 MLP Native GEMM：Routing Overhead 消融

## 状态与边界

- 分支：`feat/mlp-native-routing-overhead`；起点：`f54b779abca3d333de582f37a2a2d889c02c636c`。
- 本报告与工具为本分支独立提交；精确提交以 `git log -1` 为准，运行时 HEAD、分支、工作区、源码和配置 SHA256 写入 `identity.json`。禁止带脏工作区运行。
- Phase 0 静态复核：完成。Phase 1 A/B/C 和 Phase 2 单因素诊断工具：已实现、本地结构测试通过。
- Phase 3 真实 DCU：**BLOCKED**。本机 Darwin arm64，无 Torch、HIP、DCU。Phase 4 定量归因：**NOT_RUN**。
- 没有新的 production lightweight candidate；没有新的完整生成、Gate2、ABBA 或 Profiler 通过记录。无 integration/main 合并。
- 历史原始证据不删除、不覆盖。历史结果均不是本轮 Directly measured。

## Phase 0：静态调用路径与证据等级

证据定位均相对冻结起点；本轮不修改 native、原 installer、baseline、public_test 或 Benchmark。

原路径：`ProGenMLP.forward -> fc_in(nn.Linear) -> act -> fc_out(nn.Linear) -> output`。
候选：`block wrapper -> original block -> ProGenMLP.forward -> DecodeLinear -> route -> plan.forward / original Linear`；激活不变。

| 项目 | 等级 | 证据与边界 |
|---|---|---|
| Python 层级 | Confirmed（静态） | `mlp_native_decode_only/core.py:25-60`：block 外增加一个 forward frame；每个 Linear 增加 DecodeLinear.forward、route；fallback 还进入原 Linear 的 Module 调用。Native 则进入 pybind plan.forward；框架内部调用层数未逐帧测量。 |
| phase | Confirmed（静态） | core:12-13,46-56：signature.bind 获取 layer_past，非空 KV 长度识别 decode；ContextVar set/reset。不是单独按 M 判断阶段。 |
| 支持检查 | Confirmed（静态） | core:16-22：M、dtype/device/contiguity/dim/shape/bias；即使 prefill，也先求 supported。bias dtype/device 等安装时由 C++ 校验。 |
| solution | Confirmed（静态） | core:7-8 固定六项；C++ forward 的 map 按 M 查找，无本轮搜索。 |
| setup 生命周期 | Confirmed（静态） | `mlp_native/native.cpp:73-85`：每 Linear 的 handle、指针/原子/math 模式安装时设置；不存在每次重建 handle/descriptor。每次仍设置当前 stream、构造 shape vector。 |
| 热路径记录 | Confirmed（静态） | core:37-40：每次 Counter tuple-key 字典读改写；无每次日志 I/O。block 中有 try/finally reset；C++ 有 TORCH_CHECK/rocBLAS 状态检查。 |
| fallback | Confirmed（静态） | core:40：直接 original(x)，此 Python 路径无显式转换/复制；ATen 内部行为未由本轮 trace 确认。 |
| 同步 | Confirmed / Unknown | wrapper/C++ 无显式 device synchronize；allocator/BLAS 内部是否隐式阻塞 Unknown。不能据此声称零同步。 |
| 分配/bias | Confirmed（静态） | native.cpp:43-63：validate、guard、stream、empty、bias expand/copy_、beta=1 GEMM；forward:89 再 validate，故前向两次验证。ATen 分配和融合细节本轮 Unknown。 |
| Gate2 计时范围 | Confirmed（静态） | `tools/mlp_decode_v2.py:80-98` 在计时外 PHASE.set；只测 aa(x)/bb(x)，含 Linear wrapper/Counter/native setup/分配/bias，但不含 block phase wrapper。`mlp_native_screen.py:10-30` 含末尾同步和输出生命周期，每批16调用摊销。 |
| 主要瓶颈 | Unknown | 上述代码存在不等于性能瓶颈；未获本轮真实配对数据。 |

## 冻结设计与运行语义

配置：`tools/mlp_routing_config.json`。代表层 0/13/26，全部24个真实 MLP 输入案例（四负载 × 三层 × prefill/decode），覆盖 M=1/4/8/32/128/256/2048；M=4 的不同阶段分别保留。

复用 `mlp_native_capture.capture` 在实际 qkv_fp32_optimized 模型做两步生成，捕获原始输入、stride、权重及模型/权重/tokenizer 哈希，不从历史百分比推算。模型参数与激活对象在所有组共享，不复制模型参数、不改变 FP32。

| 模式 | 唯一差异/含义 |
|---|---|
| A | 原模型 MLP/Linear，不安装 native routing wrapper |
| B | 冻结 installer 的函数源码仅将返回改成 original(x)；保留 phase/route/Counter/plan 安装，所有 Linear 执行 ATen |
| C | 直接调用冻结 installer，不重写 forward；decode M=1/4/8 使用原 solution，其他 ATen |
| B_no_counts / C_no_counts | 分别相对 B/C，仅去掉 Counter 更新 |
| B_inline / C_inline | 分别相对 B/C，仅内联 route，保留重复 M 计算和检查顺序，消除一个 Python frame |
| C_run | 相对 C，仅用已有 plan.run(x,index) 替代 forward(x)，绕过一次 validate/map 查找；仍有 execute.validate，未删除 native 安全检查。包含 Python solution 查表代价，不是“纯少一次检查”的测量。 |

生成函数通过冻结源码做显式单因素替换，在安装时 compile，不在热路径做 mode 分支。所有诊断项仅为实验组，**不是生产候选**。descriptor/handle 已缓存，无重复构造可消融；无热路径日志可关闭。暂不缓存输入相关安全判断，不改分配/bias/GPU 运算。进一步优化须等待真实证据。

每个案例分别测完整 MLP、fc_in、fc_out；独立 fc_out 对所有组使用同一 ATen 激活输出。另验证完整 MLP 的传播数值。逐项执行现有 rtol=1e-4、atol=1e-5、有限性检查，失败立即停止，不绕过正确性。

两种 scope：

1. `gate2`：PHASE 在计时外设置，与上一轮局部 Gate2 同类计时范围。
2. `phase_envelope`：在每次隔离目标调用外加入 signature.bind / layer_past phase / ContextVar set/reset；A 无该包装。这是相同包装机制的**隔离 envelope**，不是完整 Transformer block，也不宣称覆盖原 block 完整签名参数成本。Linear 单独计时的 envelope 是诊断口径，不代表生产中每 Linear 都设置 phase。

每组8次预热；12个配对 block；每 block 随机排列所有组，再反向排列，每 leg 16次。保存全部 leg（逐次计时批次）数据，不丢弃离群值；批内16次异步调用未单独计时，以避免改变原口径。相同显式同步，wall 含调用、输出生命周期和末尾同步。host_enqueue 含可能的 runtime/allocator 等待，不是纯 CPU，也不是 kernel 时间。未测 GPU events、Runtime/Launch 分项；这些保持 Unknown。独立目标与 scope 不能相加声称等于完整 MLP。

统计：mean/median/stdev/CV，block 内两 leg 均值配对，3000次固定种子 block bootstrap 的95% CI（绝对微秒及配对相对改善）；正值表示第二组更快。统计 CI 不自动宣布晋级；亚微秒/噪声量级结果不作单一根因解释。跨案例多重比较未校正，应关注重复运行一致性。

## 证据输出

每次要求全新目录，失败也保留部分原始记录：

- `identity.json`、`config.json`、`environment.json`、`native-runtime.json`：分支/HEAD/源码配置、Torch/HIP/设备/架构、库版本。
- `model-runtime.json`、`real-calls.pt`、`semantics.json`、`capture.json`：实际模型与捕获输入证据及哈希。
- `routes.json`：计时外通过 hook 原 Linear 和代理 plan 观察**实际入口**，非仅根据 Counter 标签推测。B Counter 保留原判断的 native 意图，但实际应为 ATen；以入口观察为准。代理/hook 全部在计时前移除。
- `numerical.json`、`raw.jsonl`、`summary.json`、`status.json`、`evidence-sha256.json`：数值、原始批次、统计和运行状态。原始数据量很大时保留 results 并打包，不把输入张量提交进 git。
- `tools/check_mlp_routing_overhead.py <本轮目录>` 离线检查哈希、覆盖与重算统计。它不是完整模型正确性/晋级验收。

## 当前归因与决策（Phase 4）

| 问题 | 本轮回答 / 等级 |
|---|---|
| Q1 / 最大回退来源 | **Unknown**。等待 A→B 以及去计数/内联单因素结果。静态存在 Counter 不足以判定最大来源。 |
| Q2 / Native setup 抵消收益 | **Unknown**。等待 B→C；若明显退化，现有分配/bias/stream/双重 validate 是后续可验证目标，不是已测根因。 |
| Q3 / M=32 约19%异常 | **NOT_RUN，未复现也未证伪**。gate2 A/B/C 同输入对照优先；无法复现时应核对历史运行环境、时序及计时上下文，不强行归因。 |
| Q4 / decode 局部收益 | **Unknown**。早期约10%–12%来自 native 筛选；上一轮2.70%–4.89% decode 回退、M=32约19%回退来自冻结候选局部 Gate2。两者非同轮受控 A/B/C，不得相减。用户指定历史 `data/v2-xIYK7jBr.raw-results.tar.gz` 未在本轮重新测量。 |
| Q5 / lightweight candidate | **未构建生产候选**。仅提供诊断消融，不支持直接晋级。 |
| 新完整验收 | 当前无需执行完整 ABBA；若结果支持新生产候选，必须独立新数值 → 完整 Token → 24场景 Gate2 → 通过后 ABBA。不可复用旧24/24或4608/4608记录。 |
| 是否暂停路线 | 暂停晋级/合并，先完成本轮消融；证据尚不足以建议永久终止。若去包装后仍无稳定局部收益，再建议暂停 native MLP 路线。 |

## 服务器操作

### 20261101-163932 失败复核与安装修正

原始证据：`data/20261101-163932.raw-results.tar.gz`，保持原样。归档内9个证据哈希核对通过，运行 HEAD 为 c36f496，工作区记录为空；Torch 2.4.1、HIP 6.1.25065、BW/gfx936、严格FP32。捕获完成432条调用/48份输入，尚未进入数值及计时循环，在安装C组的 `native.LinearPlan` 构造中报 `rocBLAS status 5`。没有本轮路由/数值/性能结果，不是GEMM执行失败证据。

**Confirmed（静态与失败堆栈）：**旧工具每组为27层×2个Linear分别创建plan，7个包装组最多378个handle；B完成后C安装失败。共享参数却重复创建setup是实验工具的冗余。**Inferred：**多个handle的资源压力可能触发失败；具体构造中的rocBLAS API及资源类型仍Unknown，不能声称已经硬件确认根因。

修正仅在实验安装阶段通过 `SharedPlans` 缓存相同weight/bias对象及相同solution映射的plan。保留54个唯一plan，各组顺序执行，不并发、不增加forward代理、不改原installer/native.cpp、分配、bias或solution。B保持相同包装但无需独占一套额外handle；本轮会重新测量，不继承失败轮结论。`plan-installation.json` 每组安装后保存请求数及唯一plan数；错误增加mode文件上下文与失败plan序号、shape/device/routes。缓存只解决冗余安装，不是生产轻量路由候选。

本地缓存键/复用与原结构统计检查通过；真实DCU重跑仍NOT_RUN。若54个唯一plan以内仍失败，保留新证据，再针对构造API做单独诊断，不重试掩盖错误、不搜索solution。

修正经用户授权提交并推送；服务器先拉取并确认本分支最新提交后执行。不得 reset/stash/强制覆盖拉取失败。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin feat/mlp-native-routing-overhead
# 工作区干净且未在其他 worktree 占用时切换；分支不存在可从远端建立跟踪分支
git switch feat/mlp-native-routing-overhead
git pull --ff-only origin feat/mlp-native-routing-overhead
git status
git log -1 --format='%H %s'
ls -lh tools/mlp_routing_overhead.py tools/mlp_routing_config.json tools/mlp_routing_variants.py tools/check_mlp_routing_overhead.py
python tools/check_mlp_routing_overhead.py
git diff --check
RUN="results/mlp-native-routing-overhead/$(date +%Y%m%d-%H%M%S)"
# --out 必须尚不存在；失败保留本轮目录，修复后使用新目录
python tools/mlp_routing_overhead.py --out "$RUN"
python tools/check_mlp_routing_overhead.py "$RUN"
cat "$RUN/status.json"
tar -czf "${RUN}.raw-results.tar.gz" "$RUN"
```

回传本轮压缩包/状态后才能填充测量归因。此命令不执行 solution 搜索、Profiler、完整 Token/Benchmark，也不修改已有统计或归属算法。
