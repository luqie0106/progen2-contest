# Phase 2A v3 静态审计报告（阶段 A–D，运行前）

- 审计员：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 范围：`feat/hip-graph-decode`，仅 `tools/phase2a_mlp_graph_bench.py` 与 `docs/analysis/hip-graph-decode/*`。
- 本文件只陈述**静态可核验事实**与**代码级判定**；DCU 运行时证据一律标 `NOT_VERIFIED`，等服务器复测后补。
- 审计产物已提交到 `docs/analysis/hip-graph-decode/` 与 `tools/`；本地工作副本在 `data/hip-graph-phase2a-audit/`（gitignore）。

---

## 0. 执行摘要

- 本轮**未在 DCU 上运行**；只做源码级静态审计 + 准备复测命令。DCU 复测由用户在服务器执行（本机无 DCU、无 SSH 通道）。
- 本地 `HEAD`（分支尖端）与 `origin/feat/hip-graph-decode` 均为 `1294a2ab94031bef2f4e274c4540703eafd534a7`。**本轮 DCU 复测实际身份**为 commit `406a4a020e14920d1075d5291cb3f8335f89c943` + 修复后脚本 SHA256 `694F1613…`；原自报 "v3 PASS" 的 `e927194d5890145b2131ce4d83bba9085ccbfce7` 及其修复前脚本 `0EAE477F…` 仅作历史对照。
- **关键矛盾**：仓库同时存在"v3 已 PASS"（提交 + `PHASE2A_RESULTS.md` §11 + `PHASE2A_V3.md` §0）与"复测证据尚未生成"（`PHASE2A_V3.md` §5），且任务书明确"v3 正式 DCU 判定运行尚未执行"。→ 现有自报 PASS **全部降级为 `UNVERIFIED`**，必须以新一轮独立复测 + 独立复算为准。
- 源码级审计未发现会让门槛**假 PASS** 的数值/统计缺陷（`le()` 对 NaN/缺失字段**失败关闭**）；但发现 3 类需记录的问题（见 §6）。

---

## 1. A1 Git 与运行身份

| 项 | 值 | 状态 |
|---|---|---|
| 本地分支 | `feat/hip-graph-decode`（`.git/HEAD`） | 已核实 |
| 分支尖端 HEAD | `1294a2ab94031bef2f4e274c4540703eafd534a7` | 已核实（读 ref 文件） |
| DCU 复测实际 commit（`result.json.git_commit`） | `406a4a020e14920d1075d5291cb3f8335f89c943` | 已核实 |
| P5 三态修复 commit（待验收的 v3 修复） | `2fdf58cdfc2d919210e7761a4d9749c48b4ae8c1` | 已核实 |
| `origin/feat/hip-graph-decode` | `1294a2ab94031bef2f4e274c4540703eafd534a7` | 已核实 |
| `origin/integration/fp32-optimized` | `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56` | 已核实 |
| merge-base(HEAD, integration) | `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56` | 已核实（本地 `git merge-base`） |
| 本地工作区状态（untracked） | `## feat/hip-graph-decode...origin/feat/hip-graph-decode`（与 origin 同步）；untracked 仅 `rope_sdpa/submission/`（遗留，非本次改动；`data/` 被 gitignore） | 已核实 |
| 实验脚本 SHA256（P5 修复后，即 `2fdf58c` 及之后，含 `406a4a0`） | `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B` | 已核实 |
| 实验脚本 SHA256（P5 修复前，即 `e927194`，历史对照） | `0EAE477FAA49B1C959435E0DBA23017D64D45CC583AC1D3F94BFA5BFCBB805C0` | 已核实 |
| v3 协议文档 SHA256 | `A6C6CD2D36D156FBCE6C94D494F888C32E17B5702EC4D47AB7815FCA2C86A90F` | 已核实 |
| RESULTS.md SHA256 | `D6B9D230A67CA8A28BAD6F06533EC8C0E75C6AC7CD506B939F8E9E45F5EE1409` | 已核实 |
| PHASE0_1.md SHA256 | `48A7F4C13A0850FB71160A2655A107CA80B9C4B048C8E43014786DDA595BF79C` | 已核实 |
| Torch / HIP / 设备 | 复测实测 2.4.1 / 6.1.25065 / `BW`(gfx936) | 已核实（`PHASE2A_DCU_ACCEPTANCE.md`） |
| Python 版本 | 复测实测 3.10.16 | 已核实（`PHASE2A_DCU_ACCEPTANCE.md`） |

**身份一致性结论**：分支尖端 HEAD == origin == `1294a2a`，一致；**本轮 DCU 复测实际身份**为 commit `406a4a0` + 修复后脚本 `694F1613…`（二者一致，见 `result.json.git_commit` 与脚本 SHA256）。P5 三态修复提交 `2fdf58c` 是**待验收的 v3 修复提交**；`406a4a0` 是其直接后继（仅追加 P5 修复报告文档、不改脚本），故 `2fdf58c`/`406a4a0` 的脚本 SHA256 同为 `694F1613…`。**N2 判定规则未变**（仍是 v3 的「点估计 max≤max」包络规则）；真实 DCU 复测在此 v3 规则下判 `STOP`（N2 失败，见 `PHASE2A_DCU_ACCEPTANCE.md`）。旧快照（HEAD `e927194`、脚本 `0EAE477F…`）仅作历史对照，不再代表本轮复测身份。

---

## 2. A2 真实 MLP 实现核实

源码：`progen2/models/progen/modeling_progen.py`、`mlp_fusion/gelu.py`、`mlp_fusion/triton_gelu.py`、`progen2/models/progen/configuration_progen.py`、`progen2/checkpoints/progen2-medium/config.json`。

| # | 检查项 | 结论 | 证据 |
|---|---|---|---|
| 1 | MLP 是否 `fc_in→GELU→fc_out→dropout` | **是** | `modeling_progen.py:236-241` |
| 2 | dropout 是否恒等 | **是**（eval + p=0.0） | `configuration_progen.py:38` 默认 `resid_pdrop=0.0`；`config.json` 无 `resid_pdrop` 覆盖；`nn.Dropout(0.0).eval()` 恒等、无 kernel |
| 3 | FusedNewGELU 数学实现 | gelu_new：`0.5x(1+tanh(sqrt(2/pi)(x+0.044715x³)))` | `gelu.py:14-16` 校验原式；`triton_gelu.py:14-16` 用 `libdevice.tanh`、`enable_fp_fusion=False` |
| 4 | 是否必须 `inference_mode` | **是**（否则抛错） | `gelu.py:30-31`：training 或 grad_enabled 抛 `ValueError` |
| 5 | GELU 是否新分配输出 | **是** | `triton_gelu.py:21` `torch.empty_like(x)`（capture 期间由 graph 池处理，已由探针 §8.2 实测） |
| 6 | fc_in/fc_out 权重 shape/stride/dtype | `[6144,1536]` / `[1536,6144]`，`bias=True`（`nn.Linear` 默认），FP32 | `modeling_progen.py:230-231` + 加载 `torch_dtype=float32`；`intermediate_size=4*1536=6144`（`modeling_progen.py:247`） |
| 7 | 隐藏非连续输入/权重 | GELU 对非连续输入**抛错**（`gelu.py:32-33`），故输入必连续；`nn.Linear` 输出连续 | 已核实；真实权重 stride 待服务器 `result.json.model` 复核 |
| 8 | Graph capture 是否含正确真实算子 | **是**：`capture_graph()` 内 `mlp(static_in)` 即完整 fc_in→GELU→fc_out→dropout | `phase2a_mlp_graph_bench.py:299-335` |
| 9 | Graph 输出张量是否完整写入 | 代码级由 `static_out = run()` 承接；运行时由 NaN 哨兵（N1/L1）验证 | 代码已核实；运行时 `NOT_VERIFIED`（待复测） |
| 10 | capture 内是否混入 CPU 操作/同步/随机/分配副作用 | **无**：`torch.cuda.synchronize` 在 `with torch.cuda.graph` **之外**；capture 内无 `.item()/.cpu()`、无 `randn` | `phase2a_mlp_graph_bench.py:307-321` |

---

## 3. A3 四组对照审计

源码 `_make_call()`（`phase2a_mlp_graph_bench.py:452-464`）与 `time_group()`（`:338-360`）、`profiler_probe()`（`:363-399`）。

| 组 | 调用 | 结论 |
|---|---|---|
| G0 Eager | `mlp(source)` | 现状基准，每次新建输出 |
| G1 Eager+copy | `mlp(static_in.copy_(source))` | 拷贝成本单独暴露 |
| G2 Graph+copy | `static_in.copy_(source); graph.replay()` | 集成方案成本 |
| G3 replay-only | `graph.replay()` | replay 纯下界，仅诊断，**未**被当作可集成路径（正确） |

- 四组共用同一 `mlp` 权重、同一 `source/static_in` 形状、同一 dtype/device → **等价数学路径** ✓。
- `G2` 的 `copy_` 与 `replay()` 在**同一默认流**上按 FIFO 顺序排队 → 拷贝先于 replay 的依赖排序由流顺序保证 ✓。
- `time_group()`：每组测量前 `synchronize`，`start_event.record()` → N 次 `call()` → `end_event.record()` → `synchronize`；`host/sync` 用 `perf_counter`。指标口径为**连续调用吞吐**（脚本注释 + `PHASE2A_V3.md` §1 已声明），**不等于**真实 generate 单次交错延迟 ✓（关键限制，见 §9）。
- Profiler 与计时**分离**：计时轮（`:957-991`）在 Profiler 之外；Profiler 单独跑（`:993-997`）；计时函数 `time_group` 从不打开 profiler ✓。
- 异步污染：每组测量前有 `synchronize`，且轮序为奇数轮 G0→G1→G2→G3、偶数轮反向（`:959`），抵消漂移 ✓。

**代表性确认（本轮新增，跨文件核对）**：筛选脚本对 MLP 的唯一改动是 `mlp.act = FusedNewGELU(mlp.act).eval()`（`phase2a_mlp_graph_bench.py:290`），`ProGenMLP.forward` 原样不动；集成分支入口 `rope_fp32_fused_mlp/solution.py:27-28` 对全部 27 层 `ProGenMLP` 做的**也是同一个替换**（只换 `act`，forward 不变）。因此 Phase 2A 单层筛选的 MLP 计算路径 = 集成入口 `rope_fp32_fused_mlp` 的真实 MLP 路径，代表性成立 ✓。

---

## 4. A4 `evaluate_gates()` 数据流审计

数据流：`time_group` → `result["timing"]`（原始每轮）→ `summarize_rounds` → `result["summary"]`（median/p25/p75）→ `evaluate_gates` 读取 `summary`/`profiler`/`numerical`/`lifecycle`/`cross_shape` → `gates` → `decision`。

- **缺失/NaN 安全性**：`less_equal(a,b)=a<=b`；当 `a` 或 `b` 为 `None/NaN` 时比较结果为 `False` → 对应 gate **失败关闭**，不会假 PASS ✓。
- **零分母**：`P4d` 用 `dev_g2/dev_g0`，仅报告不计门槛；`P6` 用 `(p75-p25)/median`，若 median=0 会除零→`ZeroDivisionError`→实验失败（不会假 PASS）✓。
- **边界行为**：P1/P2/P3/P4 用 `<=`（含等号通过）；P5 的 `G3.sync < ratio×G0` 用**严格小于**（`:747` `less_equal` 实为 `<=`，见 §5 P5 专项）。

### 每个 gate 的源码位置与判定（详见 §5/§6 逐项）

| Gate | 采集字段 | 判定 |
|---|---|---|
| P0 | `summary`/`profiler` 是否含 B1、B8 | 两形状齐才过 |
| P1 | `summary.B1.G2.host_us_median ≤ 0.90×G0` | `<=` |
| P2 | `summary.B8.G2.host ≤ 0.95×G0` | `<=` |
| P3 | `summary.B1.G3.host ≤ 0.60×G0` | `<=` |
| P4 | `summary.B1/B8.G2.sync ≤ 0.90/0.95×G0.sync` | `<=` |
| P4d | `profiler.kernel_activity(G2)/kernel_activity(G0)` | 仅报告 |
| P5 | `profiler.G2.graph_launch==calls` 且 `kernel_launch≤3×calls` 且 `G3.sync<ratio×G0.sync` | strict 或 fallback |
| P6 | `summary.G0/G2` 的 `(p75-p25)/median ≤ 0.30` | `<=` |
| N1 | `numerical[].graph_finite` | 全 true |
| N2 | `numerical[].{control,graph}_ulp` 五元组包络 | 各 `<=` |
| N3 | `per_op[]` | 仅报告 |
| L1 | `lifecycle.sentinel_overwritten` | bool |
| L2 | `lifecycle.pointers.stable` | bool |
| L3 | `lifecycle.memory.{allocated,reserved}_growth_bytes` | `≤1MiB` 且 `≤16MiB` |
| L4 | `responds_to_different_input` + `interleave` + `second_request_a_ulp` 包络 | 全 true |
| L5 | `eager_after_capture` 包络 | 包络内 |
| L6 | `cross_shape[].finite` + 包络 | 全 true |

---

## 5. B 性能门槛逐项

| Gate | 阈值（源码常量） | 判定公式 | 边界 | 回归覆盖 | 误判路径 |
|---|---|---|---|---|---|
| P0 | 无 | B1、B8 均需在 `summary` 与 `profiler` | 缺一 FAIL | 无专门测试（合成结果恒含两形状） | 若只测一形状→P0 FAIL（安全） |
| P1 | `P1_B1_HOST_RATIO=0.90` | `G2.host ≤ 0.90×G0.host` | `==0.90` 通过 | `P1_boundary_pass/fail` ✓ | NaN→FAIL（安全） |
| P2 | `0.95` | `G2.host ≤ 0.95×G0.host`（B8） | `==0.95` 通过 | 无专门 B8 边界测试 | 同上 |
| P3 | `0.60` | `G3.host ≤ 0.60×G0.host`（B1） | `==0.60` 通过 | 无专门边界测试 | 同上 |
| P4 | B1 `0.90` / B8 `0.95` | `G2.sync ≤ ratio×G0.sync` | `==` 通过 | `P4_B8_boundary_pass/fail` ✓ | 同类指标中位数之比（sync/sync）✓ |
| P4d | 仅报告 | `kernel_activity(G2)/kernel_activity(G0)` | 无门槛 | 无 | **见 §6-问题2**：不含 memcpy，不能当作 fill+copy 全部设备成本 |
| P5 | `graph_launch==calls`；`kernel_launch≤3×calls`；G3.sync `<0.80×G0`(B1)/`<0.90×G0`(B8) | strict 或 fallback | 见下 | `P5_B1_replay_ratio_fail`、`P5_B8_replay_ratio_0p90_pass/fail`、`P5_kernel_launch_cap_fail` | **见 §6-问题3**：fallback 把"未观测到 graph_launch"判为可 PASS，与任务书"证据不足不得 PASS"冲突 |
| P6 | `0.30` | `(p75-p25)/median ≤ 0.30`（G0/G2，两形状） | `==0.30` 通过 | 无专门 IQR 边界测试 | 键名 bug 已修（v3 用 `host_us_p25/p75`）✓；除零→实验崩溃（安全） |

**P5 严格 vs 宽松（源码 `:734-753`）**：
- `strict`：`graph_launch==calls 且 kernel_launch≤3×calls 且 replay_cheap`。
- `fallback`：`graph_launch==0 且 kernel_launch≤3×calls 且 device_activity_count≥3×calls 且 replay_cheap` → 标 `weak_runtime_api_unobserved`。
- `runtime_ok = strict or fallback` → **两种都算通过 P5**。

---

## 6. 关键发现与风险（需在最终报告单独陈述）

### 问题 1（文档/状态矛盾）—— 已按 `UNVERIFIED` 处理
`PHASE2A_V3.md` §0 说 v3 已 PASS、产物已生成；§5 说"复测证据（尚未生成）"；任务书说"v3 判定运行尚未执行"。→ 现有自报 PASS 不可信，必须以本轮独立复测为准。

### 问题 2（P4d 口径）—— 报告层限制，非门槛缺陷
`kernel_activity_us_per_call` 在 `profiler_probe` 中**排除了 memcpy/memset**（`:380-382`），所以 P4d 只含 kernel（含 2 个 fill）不含输入拷贝的 memcpy 设备时间。真实"fill+copy 全部设备成本"需另看 `device_activity_us_per_call − kernel_activity_us_per_call`。且设备活动求和可能含重叠，不能当作关键路径延迟。→ 最终报告 §9.4 必须单列 kernel 与 memcpy。

### 问题 3（P5 fallback 与任务书冲突）—— 判定语义风险
脚本允许 `weak_runtime_api_unobserved`（未观测到 `hipGraphLaunch` 但设备活动≥3×调用）判为 P5 通过。任务书 §B P5 明确"如无法观测关键 API，标记证据不足，**不得自动 PASS**"。→ 独立判定（Phase G）将采用**更严格规则**：若复测 Profiler 无法观测 `hipGraphLaunch==calls`，判 `INCONCLUSIVE` 而非 PASS。实际 v3 自报数字是 strict 模式（`graph_launch==calls`），故若复测复现 strict，此问题不改变结论，但必须在报告里作为口径差异记录。

### 问题 4（回归覆盖缺口）—— 见 §7 矩阵，若干反例未被 `--check` 覆盖
不构成假 PASS（失败关闭），但属于"未锁定的健壮性"。

---

## 7. D 回归测试覆盖矩阵（`run_check()` 23 项 ↔ 任务书 23 反例）

任务书 §5 的 23 个反例覆盖关系（脚本 23 项测试名见 `phase2a_mlp_graph_bench.py:1357-1462`）：

| # | 任务书反例 | 覆盖 | 对应测试/说明 |
|---|---|---|---|
| 1 | B1 数据缺失 | **未覆盖** | P0 逻辑会 FAIL（安全），但无回归测试 |
| 2 | B8 数据缺失 | **未覆盖** | 同上 |
| 3 | 原始时间样本 NaN | **未覆盖** | `le()` 失败关闭，但无测试 |
| 4 | 原始时间样本 Inf | **未覆盖** | 同上 |
| 5 | sync 字段缺失 | 覆盖 ✓ | `missing_sync_field_fail` |
| 6 | Profiler graph launch 缺失 | **未覆盖** | 会走 fallback（问题 3），无测试 |
| 7 | kernel launch 超限 | 覆盖 ✓ | `P5_kernel_launch_cap_fail` |
| 8 | B1 P5 阈值==0.80 | **部分** | 只测 8.01(FAIL)、5.0(PASS)，未测 8.0 精确边界 |
| 9 | B8 P5 阈值==0.90 | 覆盖 ✓ | `P5_B8_replay_ratio_0p90_pass`（10.8==0.90×12） |
| 10 | N2 近零误差超限 | 覆盖 ✓ | `N2_nearzero_abs_fail` |
| 11 | N2 filtered ULP 超限 | **未覆盖** | 无测试改 `max_ulp_absref_ge_1e-3` |
| 12 | N2 缺少有效参考样本 | **未覆盖** | 无测试删 control |
| 13 | L3 allocated 超限 | **未覆盖** | 只测 reserved 超限 |
| 14 | L3 reserved 超限 | 覆盖 ✓ | `L3_reserved_growth_fail` |
| 15 | L4 包络超限 | 覆盖 ✓ | `L4_interleave_envelope_fail` |
| 16 | L5 包络超限 | 覆盖 ✓ | `L5_eager_after_envelope_fail` |
| 17 | L6 缺失 | 覆盖 ✓ | `L6_cross_shape_missing_fail` |
| 18 | L6 某形状超限 | 覆盖 ✓ | `L6_cross_shape_envelope_fail` |
| 19 | 输出含 NaN | 覆盖 ✓（并入非有限） | `N1_nonfinite_fail`（`graph_finite=False`） |
| 20 | 输出含 Inf | 覆盖 ✓（并入非有限） | 同上（finite 判定同时覆盖 NaN/Inf） |
| 21 | 输入 A/B 未实际变化 | **未覆盖** | L4 要求 `responds_to_different_input`，但无测试置 False |
| 22 | 形状数据被错误复用 | **未覆盖** | 无测试 |
| 23 | Profiler API 计数与调用次数不一致 | **部分** | `P5_kernel_launch_cap_fail` 覆盖 kernel；graph_launch≠calls 未测 |

**结论**：`--check` 的 23 项自检（`ulp` 定义 4 + 门槛/生命周期 19）与任务书 23 反例**不是一一对应**；有 8 项未覆盖、2 项部分覆盖。这些缺口**不改变失败关闭的结论**，但作为审计发现必须如实报告，不得宣称"23 反例全覆盖"。本轮**不新增测试**（任务书允许复用，且缺口多为失败关闭；新增测试需动判定语义则超出"最小修复"范围），在报告中如实标注。

---

## 8. 结论与下一步

1. 静态审计（A1–A4、B、C）完成；源码级未发现会让门槛**假 PASS** 的缺陷，`le()` 失败关闭、除零会崩、缺失字段→FAIL。
2. 发现 4 个需记录的问题（§6），其中**问题 1** 使现有自报 PASS 降级为 `UNVERIFIED`；**问题 3** 要求独立判定比脚本更严（weak→INCONCLUSIVE）。
3. **D 已本地执行**：`python tools/phase2a_mlp_graph_bench.py --check` → **23/23 PASS**，`{"status":"passed","failed":[]}`（退出码 0）。
4. **独立复算器已交叉校验**：`TEST_validator.py` 在同一合成结果上跑 `VALIDATE_phase2a_v3.py` 与脚本 `evaluate_gates()`，**16 个 gate 逐项一致**，独立决策与脚本决策均为 `PROCEED_TO_27_LAYER`，负对照（破坏 N1）双方同判 `STOP` → `CROSS_CHECK: PASS`。
5. 服务器复测命令见 `PHASE2A_SERVER_COMMANDS.md`（同目录；`mktemp -d` 排他目录、`${PIPESTATUS[0]}` 区分 Python/tee 退出码、固定 OUT_DIR、完整证据归档 + 独立复算器、四态最终判定）。
6. 拿到 `result.json` 后用 `tools/validate_phase2a_v3.py` 独立复算（Phase F），再给最终判定（Phase G）。
