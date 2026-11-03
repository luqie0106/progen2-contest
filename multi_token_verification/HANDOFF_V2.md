# ProGen2 FP32 Multi-Token Verification v2 — Handoff

更新日期：2026-11-03。接手本方向时先读本文；逐轮细节按需查 [V2.md](V2.md)。

## 当前结论

- **ORACLE_ONLY**：K64 理想候选四负载完整生成快筛为 **0.7883 s**，说明验证计算有足够空间；不是可部署推理成绩。
- **ORACLE_ONLY，小幅正向待确认**：宽形状 compiled Joined GEMM 在 Load2/3 同 K64 快筛分别降时 **1.62% / 3.35%**，保留 opt-in，未默认启用。
- **NO_GAIN / 停止晋级**：固定 K64 请求内历史 Draft 的最慢行接受不足。8 轮中最慢行只推进 8 Token，不能被平均接受长度掩盖。
- 尚未找到实测可行的新合法 Draft；没有本轮合法 Draft 四负载完整成绩，也没有相对另一项约 4.8 s 真实组合的收益证明。

## 分支、环境和隔离

- 分支：`exp/multi-token-verification-v2`，起点为原 Oracle 提交 `edb5b688618804404113f1109d6d93b622cadbdd`。
- 原实验 integration 基点：`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`。这不是对当前远端最新 integration 的声明。
- 已实测计算代码：`139d7751143e7d357d9f7b559d536b95199f36d2`；`139b0f5` 仅增加最近结果记录。
- 本地独立 worktree：`/private/var/folders/1d/r8d5gfd165vc5vxqxm9h5cnm0000gn/T/opencode/multi-token-verification-v2`。
- 服务器独立 worktree：`/public/home/xdzs2026_b0651/results/multi-token-verification-v2/worktree`。
- 服务器结果根目录：`/public/home/xdzs2026_b0651/results/multi-token-verification-v2/runs`。
- 已实测：BW gfx936、Torch 2.4.1、HIP 6.1.25065；FP32 highest、TF32 关闭、参数与 KV 为 FP32。
- 另一 Agent 的真实组合 premerge/ABBA 独立推进。保留其分支、工作区和产物；DCU 空闲时顺序运行本实验。
- 本地没有 DCU；由用户在服务器执行并回传证据。控制逻辑模拟不视为硬件验收。

## 关键证据索引

以下均已服务端检查及本地重新离线检查 PASS。原始包保留，避免重复采集。
本地包位于主仓库 `results/`；宽窗口包在 `results/multi-token-verification-v2/runs/`。

| 包名（省略 `.tar`） | 执行提交 | 内容 |
| --- | --- | --- |
| `20261103T143737Z-exp-multi-token-verification-v2-bvt4ftzo` | `795f996` | 四负载 K16/32/64 完整 Oracle 快筛 |
| `20261103T145253Z-exp-multi-token-verification-v2-00nfz1zp` | `93d0645` | Load2/3 合法历史 Draft，各 8 轮 |
| `20261103T145835Z-exp-multi-token-verification-v2-ax974w2y` | `dd365c3` | K64 Eager/Graph 定向 Probe，CSV、设备 CSV、Trace |
| `20261103T150757Z-exp-multi-token-verification-v2-fkjz2z54` | `139d775` | Load2/3 compiled Joined GEMM 同 K64 完整 Oracle A/C |

### 宽窗口完整生成（秒）

| Load | 同轮 Integration | K16 | K32 | K64 |
| --- | ---: | ---: | ---: | ---: |
| B1/L32/G256 | 1.2755 | 0.2489 | 0.1466 | 0.1119 |
| B8/L32/G256 | 1.6156 | 0.5556 | 0.3042 | 0.2108 |
| B4/L32/G512 | 2.7709 | 0.7812 | 0.5947 | 0.3109 |
| B4/L512/G64 | 0.4844 | 0.2182 | 0.1893 | 0.1546 |
| 合计 | 6.1464 | 1.8039 | 1.2348 | **0.7883** |

三档完整 Token 全一致。K64 验证轮数为 4/4/8/1，另加一次 Prefill。
这是单次快筛，无交替复测；相对 1.1 s 仅剩约 311.7 ms 额外总预算，且假设接受率不变。

### K64 成本定位

| 指标 | Load2 | Load3 |
| --- | ---: | ---: |
| 未采集 Eager / Graph 墙钟 ms | 46.112 / 45.456 | 32.485 / 34.528 |
| 采集 Eager Kernel duration 累计 ms | 44.681 | 31.436 |
| ATen mm + addmm 设备累计 ms | 29.075 | 19.846 |
| SDPA 设备累计 ms | 7.746 | 6.278 |
| 采集 Graph 窗口时间线空隙 | 3.13% | 3.87% |

优先检查稠密 GEMM；缺少带宽计数器，不能断言 memory-bound。CSV 包含算子、设备事件及标注，不能直接相加百分比。
Joined QKV/fc_in 共用 mm，无法可靠拆开 fc_in；没有完整 MLP 独立小计。
采集仅在 position=32，不能代表后续所有位置。设备累计时间不是完整生成墙钟。

### Compiled Joined GEMM 完整 A/C（秒）

| Load | ATen K64 | Compiled Joined K64 | 降时 |
| --- | ---: | ---: | ---: |
| Load2 | 0.208547 | 0.205170 | 1.62% |
| Load3 | 0.305505 | 0.295261 | 3.35% |
| 两负载合计 | 0.514052 | 0.500432 | 2.65% |

完整输出一致、FP32 KV 和逻辑长度通过；验证轮数不变。每负载一次 A 后 C，小收益可能受噪声/顺序影响。
Load1/4 未重测，不能拼历史样本给新四负载总成绩。

### 合法 Draft 的停止依据

已有 `HistoryCandidates` 为请求内 n-gram 频率/最近历史缓存；草稿仅扩展临时上下文，不进入已观察统计。

| 指标 | Load2 | Load3 |
| --- | ---: | ---: |
| 平均接受候选 / 活跃行 / 轮 | 12.50 | 20.09 |
| 接受长度 P50 / P90 / P99 | 0 / 64 / 64 | 0 / 64 / 64 |
| Draft 平均 ms/轮 | 2.706 | 1.547 |
| 8 轮后的逐行已生成长度 | 256,10,256,9,10,11,10,256 | 267,10,393,9 |

两个负载的零基 row 3 都连续零接受。已生成前缀精确一致，真实覆盖 B8 分歧推进、完成行 padding 和拒绝后覆写暂存 KV；这不是所有边界或完整生成验收。
线性外推 12.20/18.51 s 只是探针估计，不是成绩。停止扩建固定 K64 历史 Draft，不重复跑完整负载确认明显低接受方向。

## 执行路径及入口

- 正式 submission 没有接入本实验。`tools/run_multi_token_verification.py` 是实验入口。
- `multi_token_verification/batched.py::_verify_rows`：逐行位置、sizes、因果/padding mask、暂存 KV 与 FP32 验证。
- `recovery.py`：固定桶 Graph；宽实验使用 64 padding，Graph 桶按需准备。
- `tools/multi_token_oracle.py`：参考辅助候选仅用于显式 Oracle 诊断；实际 target 计算和精确提交仍执行。
- `tools/multi_token_compute.py`：同 K64 ATen/compiled-joined 对照，仅 Load2/3。
- `verification_joined_compiled` 默认关闭。开启时复用 `_compiled_linear`，按 `[B,65,1536]` 实际形状编译（M520/M260）；不是 scoped F168，也不是套用 M1/4/8 原生计划。
- `tools/multi_token_draft.py`：合法历史 Draft 八轮上限探针；参考只在生成后核对。
- `tools/multi_token_probe.py`：既有 Eager/Graph 定向采集。后续修改 profiler 前读 `docs/PROFILING.md`。
- 完整计时包括 Prefill、候选构造、验证、同步、提交、输出转换；reset、编译和 Graph 准备在计时外。

## 接手后的行动顺序

1. **复用本页证据**，不要重跑 K16/32/64 或已停止的历史 Draft。
2. 若继续保留 compiled Joined，做一次小规模镜像顺序确认，或与第二个有测量依据的候选一起快筛；先修改最小入口，避免再建通用 runner。完成条件：同 K、完整输出精确、保存全部样本并报告配对降时。
3. 第二项优化最多选一项：优先评估 fc_out/Attention 的实际宽形状路径。现有有效长度/Tile128 Attention 和 scoped F168 并未在此验证可直接复用；先查约束，再实现。出现 Token 错误立即停止，明显负收益不晋级。
4. 新合法 Draft 必须提出不同于已失败历史缓存的机制。先检查是否确有可复用权重/特征；未验证存在轻量 Draft 资产。小探针必须计入 Draft 成本、逐行连续匹配与最慢行，不能只看接受均值。成本或接受不足就停止。
5. 只有合法 Draft 有可行证据，才接四负载完整生成；届时取最新真实组合的实际入口和同轮基线，不以旧 6.1464 s 代替当前真实方案。

保留严格 FP32、原始公开输入、Greedy argmax/tie-breaking、停止条件和长度语义。Oracle 与合法 Draft 代码/结果明确区分；未来参考 Token 只能进入 Oracle 诊断。

## 后续 Oracle 性能探索：目标、执行与测试

这条支线继续追求**理想候选验证的计算下界**，与合法 Draft 可部署性分别推进。
0.7883 s 是旧路径的实测快筛，不是当前最优值或理论极限。新增优化需要同轮控制，不能累加历史收益。

### O1：确认宽 GEMM 的收益，再扩展到 fc_out

- 假设：现有 compiled Joined 的小幅收益可重复；fc_out 也可能受益于宽矩阵专用计划。
- 执行：先在现有 `compute-wide` 中增加一轮镜像 C/A（无需正式多轮 ABBA），保留原始 A/C 与新样本，避免挑最佳。
- 若 joined 收益保持，复用已有 FP32 compile/native GEMM 能力，仅为宽 fc_out 新增 opt-in 路径；不要复用只验收 M1/4/8 的 solution id。
- 测试：固定 K64 和相同 capacity，以原 ATen、compiled Joined、fc_out 单项逐项比较 Load2/3 完整生成；仅两个单项均正向时比较组合。编译/capture 全部在计时外。
- 门槛：所有完整 Token、FP32 KV、逻辑长度和轮数通过；负收益停止，噪声内波动标 `INCONCLUSIVE`。保持正向后才补四负载，不重测 K16/32。

### O2：多查询有效长度 Attention

- 假设：当前 math SDPA 对固定 KV capacity 计算，早期轮次有被 mask 掩盖的无效列；宽 Query 下可能值得减少计算。
- 执行：先检查现有有效长度和 Tile128 内核是否支持 Q>1、每行独立 position/sizes、因果对角线及 FP32 数值要求。
  只能单步的内核不可直接替换；优先最小适配。可选择长度分桶 Graph 的裁剪 SDPA，或真正支持多查询的 FP32 内核，先实现一种。
- 测试：不再全模型 profiling。用已保存 Trace 定位，补最小 Attention 固定工作量测试：Q 宽 65，早/中/末上下文，B4/B8；包含每行不同长度、候选拒绝后的陈旧 KV、padding query 以及完成行。
  算子数值门槛沿用项目既有标准，完整 Token 精确是额外必需门槛，不能用近似 logits 替代。
- 随后只做 Load2/3 同 K64 完整 A/C；若正向再和已确认 GEMM 组合，再补四负载。
- 边界：Trace 初始窗口中 SDPA 约 18%–20% 的设备累计说明值得评估，但不能据此保证同等完整降时；Load4 Prefill 占比高，Decode Attention 改进收益可能很小。

### O3：有边界地探索 K128，不无限扩大窗口

- 优先级：先完成 O1 或 O2 的一项有效快筛，再决定是否扩大 K；当前没有 K128 实现或结果。
- 假设：K32→64 的验证成本增长小于推进量增长，可能还有权重复用空间；K128 也可能触发更差 GEMM/Attention 计划或容量压力。
- 执行：只增加 K128 一档和必要 Graph 桶、padding。参考候选仍走真实验证，保留最后位置 logits 对齐、bonus Token 与生成末尾裁剪。
  所有比较窗口共享同一物理 capacity/padding，避免把 cache 变化误当 K 收益。先检查新 Graph 显存，避免同时保留不需要的桶。
- 测试：先 Load2/3 的 K64 对 K128 一次完整快筛；K128 回退则停止。正向才补 Load1/4；Load4 最多 64 个新 Token，本来只需一轮 K64 验证，不能为了 K128 额外填充无用计算。
- 门槛：轮数与 `ceil((G-1)/(K+1))` 一致、每行逻辑 KV 长度正确、所有完整输出一致。只在明显正向时做少量交替确认，不继续自动扩 K256。

### O4：固定最终路径的四负载结果

- 执行：从已确认单项中选一个固定组合和窗口策略，在四负载同轮跑控制/候选；保持原公开负载与完整生成计时。
- 输出：逐负载及合计时间、Prefill/Decode、候选/管理时间、验证调用数、每轮成本、实际 kernel/Graph 路径及提交身份。
- 正向时做小规模镜像/交替复测，不从多个运行挑每负载最优值拼成绩。
- 最终始终标 `ORACLE_ONLY`。低于 0.7883 s 的新记录也不能作为真实推理收益；真实 Draft 的预算应按新时间重新计算，并单独评估接受损失。

### 本地与硬件测试分工

- 修改查找/提交/桶逻辑：运行 `tools/check_multi_token_logic.py`、`tools/check_multi_token_oracle.py`；改 Draft 跑 `tools/check_multi_token_draft.py`；改计算证据入口跑 `tools/check_multi_token_compute.py`，外加 `git diff --check`。
- 新算子/执行计划：本地模拟只检验编排。真实 DCU 必须检查实际 dtype、TF32 状态、相关计算源码/关键编译产物身份及完整 Token，沿用已有数值门槛，不临时放宽。
- 每个实验只收集本次必要证据，复用现有 runner 和权限/打包工具；记录失败和负样本，失败不自动重试。
- 性能测量与 profiler 分开；推理计时区间不做 SHA 扫描、trace 聚合或文件保存。

## 服务器命令（按需执行，不是要求重跑）

同步与确认独立 worktree：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin exp/multi-token-verification-v2
cd /public/home/xdzs2026_b0651/results/multi-token-verification-v2/worktree
git status
git branch --show-current
git pull --ff-only origin exp/multi-token-verification-v2
git rev-parse HEAD
ls -lh tools/multi_token_compute.py tools/run_multi_token_verification.sh
```

仅需要复现当前计算候选时，在上面同步命令之后执行：

```bash
MULTI_TOKEN_RESULTS_ROOT=/public/home/xdzs2026_b0651/results/multi-token-verification-v2/runs \
  bash tools/run_multi_token_verification.sh --stage compute-wide
```

已有最新计算证据无需 DCU，可直接离线检查：

```bash
python tools/run_multi_token_verification.py --check \
  /public/home/xdzs2026_b0651/results/multi-token-verification-v2/runs/20261103T150757Z-exp-multi-token-verification-v2-fkjz2z54
```

runner 成功/失败均打印 `EVIDENCE_TAR`。新结果保持独立目录，复用 `tools/run_storage.py` 设置下载权限；不跟随模型符号链接改权限。保留原始 JSON、日志、退出码、身份与样本。占位文字和说明不应粘贴到终端。
