# Grouped QKV + FP32 integration：组合审查（等待真实 DCU）

状态：真实 DCU 冒烟、四负载 ABBA 及本地离线复核全部完成；正确性和本轮预设稳定增量筛选通过。
相对当前集成入口累计耗时下降 **8.4504%**。完整实验产物与审核先保存于独立组合分支；本轮经用户授权，真实 merge 到 `integration/fp32-optimized`，当前集成入口更新为 `qkv_fp32_optimized`。实测提交仍为 `4c379c6`，合并不改变已测计算路径。

## 真实 DCU 结果与最终审核

回传：`session.Rg7mkN.tar.gz`；采集目录 `session.Rg7mkN/abba-0pl0erlo`。
实际运行提交 `4c379c6b91f77a712f48b3098dd7883dbdcd6702`，分支 `exp/qkv-fp32-optimized`。
2026-10-31 16:30:40–16:46:52（Asia/Shanghai），依次静态检查、安装身份检查、smoke-A/B、smoke-review、A1/B1/B2/A2、review；17 个子进程退出码均为 0，驱动与采集退出码均为 0。

结论：本轮真实 DCU 正确性及预设稳定增量筛选通过，可进入后续集成审阅。
实验结果提交 `89cf566` 保留于原组合历史；本轮将该分支真实合并回集成分支，原始证据保持不改。

### 数值正确性

- B8/L32/8 Token：A、B 各自与 public reference 前 8 Token 均为 64/64；A/B 自由生成及共享 A 历史的 token 选择一致。
- 原始 capture 重新检查：A free、B free/shared 的 logits shape 均为 `[8,8,32]`，全部有限。
- 共享历史 logits 最大绝对误差 `7.62939453125e-05`；64 个 step/sample logits 向量均非位相同。最低 cosine 为 `0.9999999999999876`。通过的是预设 Token 正确性要求，不宣称 logits 位等价。
- 四负载 ABBA：warmup=3、repeat=5、无 Profiler，80 次完整生成全部一致，共 92,160/92,160 Token positions（A、B 各 46,080）。

### 相对当前集成入口的独立增量

A=`attention_rope_layout`；B=`qkv_fp32_optimized`。每负载每方案合计 10 次 measured call；所有样本保留，不剔除任何测量。

| 负载 | A 均值 (s) | B 均值 (s) | 耗时下降 | A1→B1 | A2→B2 |
|---|---:|---:|---:|---:|---:|
| load1_b1_l32_g256 | 6.513538 | 5.931116 | 8.9417% | 8.9046% | 8.9782% |
| load2_b8_l32_g256 | 6.468042 | 5.949052 | 8.0239% | 7.5239% | 8.5240% |
| load3_b4_l32_g512 | 13.123046 | 12.024703 | 8.3696% | 8.2315% | 8.5093% |
| load4_b4_l512_g64 | 1.667587 | 1.520484 | 8.8213% | 9.1381% | 8.5009% |

A 累计耗时 `277.7221255262848 s`，B 累计 `254.2535344583448 s`。
本轮独立耗时降幅 `100 × (1 - 254.2535344583448 / 277.7221255262848) = 8.450385803243766%`。
这完全来自当前 A/B 原始测量，不引用或叠加独立 QKV 相对原始 baseline 的旧收益。

四负载两个 AB 对的降幅均为正；每个负载均满足 `max(B)<min(A)`。
A1→A2 漂移依负载为 `+1.6386%、-0.0088%、-1.1898%、-1.1447%`；B1→B2 为 `+1.5565%、-1.0902%、-1.4890%、-0.4515%`。
收益与阶段内范围分离在本轮所有负载成立，符合预先写入的保守稳定性筛选。
这是一轮 ABBA 的观测结论，不外推跨机器/跨日稳定性或正式赛事成绩。

### 配置身份与原始证据审核

- 所有阶段均固定 FP32、Math SDPA、native SDPA layout、27 层 RoPE cache/expanded/fused/full-head output、27 个 custom GELU；compile/KV optimization 关闭。
- A 的 27 层 grouped 标记均关闭，B 的 27 层均开启，权重 shape/stride 均为 `[4608,1536]` / `[1536,1]`。同类 A、B 各自 forward code SHA256 在两次重复间一致，全部阶段 SDPA code SHA256 相同。
- `PROGEN_QKV_GROUPED=1` 在 A/B 环境中都存在；A 入口不使用该开关。身份结论以同进程实际安装对象、forward 拆分和 grouped 标记为准，不能仅凭环境变量判定。
- 每个进程的 `OBSERVED_RUNTIME=` stdout JSON 与 `runtime.json` 完全一致；后者最终 metadata 与本进程 Benchmark JSON 完全一致。
- 80 条 `MEASURE_END` 的 PID/负载/iteration/耗时，以及 80 条可读输出的 time/same/total，与原始 JSON 逐项核对通过。
- Git SHA 和原始工作区前后完全一致；仅含修复规则允许的六个服务器文件，未提交源码为零。
- 315 个已记录文件哈希均与实际运行 Git 提交逐个匹配，全部 tracked 运行代码都在其中。原采集器对三个中文文档路径使用 Git 引号表示，导致它们未进入哈希：`docs/DCU平台使用.pdf`、`docs/报告模板.docx`、`docs/赛题说明.docx`。不将这三份文档表述为已做内容核对。
- 6 份进程快照未见额外 Python 推理/Profiler 工作；这只能说明快照时点，不证明其他时段或其他容器没有竞争。
- stderr 仅有 Transformers GenerationMixin 提示及未编译 memory-efficient attention 提示；A/B 均相同，未出现 traceback；源码与实际 metadata 确认本轮使用 Math SDPA。
- 环境来自实际进程与 pip freeze：设备 `BW`，Torch `2.4.1`，`torch.version.hip=6.1.25065`，torch build config 另报 HIP Runtime `6.1.25085`；两种记录均原样保留。Transformers `4.46.3`、tokenizers `0.20.3`，Triton wheel 标识 `3.0.0+das.opt4.dtk2504`；相关环境开关及完整构建信息见原始文件。

### 产物与重算

- `artifacts/session.Rg7mkN.tar.gz`：用户回传原包，SHA256 `aecbabc95270e1fa6c3fb980f0737354068d88b7ae461ffba9abae2eb9dea83f`。
- `original/session.Rg7mkN/`：原包 56 个文件的原样展开，逐文件与 tar 内容核对通过。包含原始 JSON、完整 stdout/stderr、capture.pt、命令、退出码、Git/工作区、配置身份、环境和进程快照。
- `audit/offline-review.*`：本地离线重审输出和退出码；重算 review.json、smoke-report.json 与服务器原始 JSON 完全相等（按解析内容比较）。本地仅重算保存的数据，不再执行推理。
- `audit/provenance-review.json`、`audit/provenance.*`：源码/原包/stdout/JSON 身份交叉核对。
- `audit/capture-review.json`：原 capture 有限性、形状及 token/logit 核对。

原始数据保持不改，重审在本地 `data/` 副本执行，报告和审核输出单独保存。原 metadata 的 `numerical_acceptance=requires_combined_dcu_validation` 为采集前构造期的固定描述，不回写原始证据；实测审核结论以上述结果为准。

复核原包、源码及 stdout/JSON：

```bash
python docs/analysis/qkv-fp32-optimized/audit_run.py
```

重算数值和性能审核时，先把原包展开到独立工作目录，然后显式传该目录，避免重写保存的原始展开：

```bash
mkdir -p data/qkv-replay-Rg7mkN
tar -xzf docs/analysis/qkv-fp32-optimized/artifacts/session.Rg7mkN.tar.gz -C data/qkv-replay-Rg7mkN
python tools/review_qkv_combination.py data/qkv-replay-Rg7mkN/session.Rg7mkN/abba-0pl0erlo
```

以下为实现审查、本地准备及历史启动修复记录。

## 分支与真实合并

- 组合分支：`exp/qkv-fp32-optimized`。
- 起点：QKV `bdcb2eded2a04b1f37bc54dabff28569c20d758d`。
- 合入：`integration/fp32-optimized` 的 `41d52a619965ce1cd9865704c7904646f013a1e9`。
- 真实双亲 merge：`601246a38537e48a7d5f61115bea8f0958f1dbf4`，第一父提交为 QKV，第二父提交为集成方案。
- 公共诊断、Benchmark、Profiler、run_storage 的冲突/差异采用集成方案版本；不更改计时、一致率或归属算法。
- 真实 merge 同时保留 QKV 历史中的独立实验、分析及 quant_components 文件；组合入口不加载这些其他实验路径。

## 安装器审查与最小组合

独立 `qkv_grouped.install_grouped_qkv` 在载入权重后替换整个 forward，并绑定上游原始 RoPE 函数。
直接在集成构造后调用会覆盖 cached/full-head RoPE forward 和 SDPA 的 forward 参数保护，因此组合入口不调用它。

新入口 `qkv_fp32_optimized` 继承当前 `attention_rope_layout.Solution`。安装顺序仍为：

1. 上游模型以 FP32 载入；
2. 原 `install_full_head` 使用 `FullHeadTables` 安装共享缓存、expanded 表、fused/full-head RoPE；
3. 在同一次 AST 生成中只替换 `mp_num=8` 的 QKV split/head 段；
4. 使用原 QKV `group_perm` 将权重行置换为 `[Q全部 heads | V全部 heads | K全部 heads]`，保留 Parameter 对象；
5. 原父构造安装 SDPA 和 custom GELU。

`install_full_head` 仅新增默认关闭的 split_transform 构造钩子。A 不传该钩子，保持原拆分。
B 使用 `view`，不能形成 view 时直接报错，不隐式 reshape 复制或退回其他路径。
验证上游 split AST 完整匹配后才替换；只接受现有无 bias、mp_num=8 的投影。

保留项：RoPE cache/expanded/fused/full-head output、SDPA Math、custom GELU、动态 KV 拼接、输出投影、mask 与缓存 offset。
FP32、`generate(prefixes, max_new_tokens)`、`baseline/solution.py`、`public_test.py` 与 Benchmark 保持原规则。
`qkv_layout=native` 表示 SDPA 不额外 contiguous；B 的实际投影布局另记 `qkv_projection_layout=grouped-q-v-k`。
B 固定启用 grouped，拒绝 `PROGEN_QKV_GROUPED=0`，A 由实际模块确认没有 grouped 标记。

## 本地证据

原始 stdout/stderr、精确命令、退出码、运行时间、源文件 SHA256 和运行时工作区状态见 `local/manifest.json`。
该 manifest 对应实现未提交时的内容，以内容哈希识别；不冒充最终提交上的硬件验证。
使用本地 Torch 2.4.1 CPU，stderr 中保留未安装 NumPy 的警告。

- 生产形状静态检查：16 heads、head_dim=96、embed_dim=1536、8 分组，B1/S1、B8/S1、B8/S32、B4/S512；Q/V/K 元素次序正确且均共享投影存储，实际 stride 全部保存。
- 16 个 tiny Attention forward 用例：B1/B8，partial/full rotary，prefill S5、cached S1/S1/S2；输出和 KV 通过 rtol=1e-5、atol=1e-6 检查，本次输出最大绝对误差均为 0。
- 验证权重置换双射及逆置换、Parameter 身份、重复安装拒绝；移除各自拆分段后，生成 forward 的 AST 完全一致。
- 真实父构造与 27 层安装对象身份检查通过（仅替代重型 loader 和 Triton 导入）；将 A 冒标为 B 会被拒绝。
- 原 full-head 回归：41 个 kernel AST 模拟用例、16 个 forward 用例通过。
- 父组合构造回归：4 项通过。Python 编译、shell 语法及 git diff --check 通过。

上述检查没有执行真实 HIP kernel、完整模型 DCU 推理或性能测量。

## 服务器采集与配置身份

`tools/run_qkv_combination.sh` 为本次调用建立独立 session，保存驱动完整 stdout/stderr 和退出状态，结束后无论成功失败均打包。
Python 驱动记录 Git SHA/分支/工作区、全部 tracked 文件内容哈希（运行前后对照）、Python 路径、平台/主机、pip freeze、相关运行开关与进程快照。
每个进程记录完整 argv/可重现命令、起止 UTC、stdout/stderr、退出码。

每个真正加载模型并执行负载的进程在同一进程内保存 `runtime.json`：

- 实际最终 metadata、PID、Torch/HIP/device/config、实际环境开关；
- 27 层 grouped 标记、权重 shape/stride、实际 forward 和 SDPA code SHA256；
- 解开 SDPA wrapper，确认其绑定当前模块；cached lookup 和 full-head callable 必须绑定本模型的同一 RoPE 表；
- 确认 grouped view/upstream split、SDPA native layout/scale、FullHeadTables、27 个实际 FusedNewGELU、全模型 FP32。

该证据来自实际安装对象，不是人工转抄实验配置。Benchmark 自身最终 metadata 必须与同进程 runtime metadata 一致。

顺序为 CPU 静态检查 → 安装身份自检 → 独立进程 smoke-A/smoke-B → smoke 审核 → A1/B1/B2/A2。
smoke 为 B8/8 Token，包含 prefill 和 cached decode；保存 native/free/shared-history capture、全部 logits、token 比较和逐位置误差。
拒绝非有限 logits，要求 A/B 自由生成 64/64 tokens 一致，且两者各自与 public reference 前 8 Token 达到 64/64。
不要求 logits 位相同，不把短窗口当完整 Benchmark。

A=`attention_rope_layout`，B=`qkv_fp32_optimized`。四负载完整生成，warmup=3、repeat=5，无 Profiler。
共 80 次测量，全部保留 time_s 和 same/total，要求 92,160/92,160 token positions 一致。
不再运行原始 baseline 对照。

## 审核与收益口径

离线审核只接受显式提供的本轮目录，核对命令、退出状态、同 SHA/已提交源码与允许的服务器文件/源哈希、最终 metadata 与安装身份、阶段顺序及四负载完整性。
每负载展示所有样本、四阶段均值、两个 AB 对增量、A/B 漂移、变异系数和样本范围分离情况。
总体增量为 `1 - sum(B全部耗时)/sum(A全部耗时)`，只相对当前集成入口。
独立实验相对原始 baseline 的既有收益不进入本轮增量计算。

预先采用保守的稳定性筛选：每个负载两个 AB 对都为正，且该负载 `max(B)<min(A)`。
这是本轮样本筛选，不能宣称统计显著性或排除竞争负载；仍需人工审阅完整进程快照与漂移。
不满足则标记 hold；满足仅为 eligible_for_manual_review，不自动合入。
上述为预设检查口径；本轮实测收益与审核结论见上文。

## 运行命令

以下代码需先推送到独立实验分支；是否已经推送以交付消息和远端 SHA 为准。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/qkv-fp32-optimized
git pull --ff-only origin exp/qkv-fp32-optimized
git status
git rev-parse HEAD
ls -lh qkv_fp32_optimized/solution.py tools/run_qkv_combination.sh tools/run_qkv_combination.py tools/review_qkv_combination.py
bash tools/run_qkv_combination.sh
```

脚本打印 `SESSION=...`、`EXIT=...`、`ARTIFACT=...tar.gz`。
无自动重试、stash、reset 或覆盖。拉取失败、存在未提交源码、未知未跟踪文件或任意正确性检查失败时，根据实际输出处理，不继续采集。

离线重审使用本轮 `runner.stdout` 中的 EXACT_RUN，不选择最新/旧目录：

```bash
cd /root/progen2-contest
RUN=/本轮实际打印的/abba-目录
python tools/review_qkv_combination.py "$RUN" > "$RUN/offline-review.stdout" 2> "$RUN/offline-review.stderr"
rc=$?
printf '%s\n' "$rc" > "$RUN/offline-review-exit-code.txt"
```

首次自动 review 已包含在 session 包中。若额外离线检查，再打包包含这些输出的实际 session，并回传整个包；需保留 raw JSON、capture.pt、全部日志和 manifest，不只回传 review.json。


## 2026-10-31 启动检查修复

回传 `session.AB5y1n/abba-sj2he81p` 在 `f9e9ae6` 启动即失败：
`Commit changes first; dirty source is not accepted`。manifest 中 processes 为空，尚未执行静态检查、加载模型或采集 DCU。
完整状态只有六个未跟踪的服务器文件：`checkpoints`、`fixed-attention-results.tar.gz`、
`low-precision-evidence.tar.gz`、`precision-point-results.tar.gz`、`precision-review-results.tar.gz`、`tunableop_results0.csv`。
根因为启动条件把这些非源码文件也当作未提交源码；不涉及 QKV 数值或性能失败。

新增采集/审核共用的精确路径规则，仅允许上述未跟踪根路径（checkpoints 兼容目录末尾斜线）。
不使用通用压缩包/CSV 扩展名豁免，不修改或删除服务器文件，不改 .gitignore。
已跟踪修改、暂存修改和其他未跟踪路径仍拒绝。
保留原始 git_status；要求采集前后完全一致，Benchmark 的分支及工作区状态也必须与 manifest 一致。
原有 tracked 源文件 SHA256 前后对照、最终 runtime 身份、数值及 ABBA 门槛全部保留。

本地真实临时 Git 仓库回归通过：六个实际路径通过；已跟踪/暂存源码修改、未知 .py/.tar.gz/.csv、错误分支与阶段间工作区变化均被拒绝。
已用原失败 manifest 重放采集和 Benchmark 状态规则，两者通过。
新证据见 `local/status-fix.json` 与 `local/status-fix.stdout/stderr`。
这是启动规则修复证据，不能将旧失败目录改判为成功；需在更新后的提交重新产生本轮运行目录。
