# Grouped QKV + FP32 integration：组合审查（等待真实 DCU）

状态：本地结构、CPU 模拟及配置身份检查通过；真实 B8/8 Token、四负载 ABBA 尚未执行。
没有组合性能结论，不满足集成准入条件，不修改或合并 `integration/fp32-optimized`。
本地没有 DCU；下一阶段由用户在服务器执行，并回传本轮完整压缩包后补充实测审核和结果提交。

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
硬件结果回传前，收益与最终准入结论均为 pending。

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
