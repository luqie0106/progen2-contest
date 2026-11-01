# 当前 FP32 integration 状态与正式采集方案

状态：**等待服务器正式采集，尚未完成性能基线与最终瓶颈排序。**

本地确认 `integration/fp32-optimized` 的 HEAD 为 `11e27f85bf3e64202c0e3772bf19571eae762a28`，修改前工作区干净。本轮只新增采集编排、离线汇总与本报告；没有修改运行时代码、Benchmark、Profiler，也没有实施优化或合入低精度分支。新增文件未提交、未推送，远端没有本轮采集脚本。

## 1. 运行身份与环境

- A：该提交下的原始 `baseline` 入口，不是旧优化入口。
- B：同一提交下的 `qkv_fp32_optimized` 入口；复用已有同进程安装身份检查，要求27层 grouped QKV、原 full-head RoPE、Math SDPA、custom GELU、FP32，compile/KV optimization 关闭。
- 正式采集固定上述分支和完整 SHA，不为加入分析脚本移动 HEAD。新增脚本以未跟踪文件部署，其内容 SHA256 进入 manifest。已跟踪文件有改动时拒绝运行；只允许既有精确服务器产物路径和本轮新增文件。
- 每个进程记录分支、HEAD、`git status --short`、完整命令、时间和原始目录。每个推理进程保存 Torch/HIP/device、实际模型配置、metadata、构建配置；首次采集前保存模型文件、tokenizer 和全部 tracked 源码 SHA256。
- 实际环境尚未取得。历史 Torch 2.4.1/HIP 6.1.25065 不能代替本轮记录。进程快照只能说明快照时点，不能证明整个运行没有其他负载。

## 2. 正式 Benchmark 与四负载逐次结果

待运行 `A1 → B1 → B2 → A2`，每个为独立进程，全部采用原 Benchmark 的 `--warmup 3 --repeat 5 --measurement-timestamps`。每个进程包含全部四负载：

|负载|A1|B1|B2|A2|
|---|---|---|---|---|
|load1_b1_l32_g256|待采集|待采集|待采集|待采集|
|load2_b8_l32_g256|待采集|待采集|待采集|待采集|
|load3_b4_l32_g512|待采集|待采集|待采集|待采集|
|load4_b4_l512_g64|待采集|待采集|待采集|待采集|

将保留80次完整测量、原始 result.json 和完整日志。`measurements.csv` 给出逐次 time/same/total；`summary.json` 和 `report.md` 给出各侧10个样本、mean/median/样本stdev/CV、各阶段均值、A/B漂移、反序进程配对差值及同序号重复差值。

耗时变化定义为 `100 × (B/A − 1)`，负值为改善。四负载整体用同等重复次数下的总耗时比，同时列出四负载均值之和与每侧40次测量总和。不拼接历史收益。

仅有两个进程配对时，进程内5次重复不是5个独立环境实验。脚本输出固定 seed、10000次按进程配对重采样的描述性bootstrap 95%区间；只有两个抽样单位，区间很弱，不支持严格统计显著性或硬件受控结论。

## 3. 精度门槛

尚无本轮精度结果。所有四负载每次均要求公开参考的 `same == total`。

独立 worker 复用原 Benchmark/Profiler 入口，只在模型加载后记录身份、原有输出校验位置增加记录。计时区间、generate、模型 forward、公开参考和一致率规则不变；不增加推理。原始输出与逐位置差异在计时结束后保存到 `outputs.json`，位置采用零起始 batch/token 索引。首次不一致立即异常退出，不执行后续运行、不产生性能推广结论。失败当次尚未写入原 Benchmark runs 的耗时和输出保存在该 sidecar 中；不会伪造原始 result.json 的记录。

该层会在测量间增加少量记录开销，A/B采用同一层。它不等同于完全没有编排记录的运行环境。

## 4. B1 / B8 Profiler

仅采当前 B 入口的 B1、B8，各8 Token，包含prefill。参数为 `--measure-unprofiled --activities cpu+cuda --module-scopes --module-report --trace`；无Profiler timing与采集调用输入和长度匹配，但只是单次短窗口诊断。显式导出 Trace 是为满足本轮离线 busy/idle 统计，不修改 Profiler 默认行为。

每个采集目录运行既有 `tools/check_profile_accounting.py`。保存原始算子、device、modules、module_ops、hierarchy、metadata、Trace和摘要文件。partial 覆盖率及缺失/歧义/模型外活动以原 metadata 为准，accounting pass 不表示完整归属。

当前结果均待采集：CPU/DCU Self /step、kernel数量、host runtime API数量与明细、launch API数量、copy/memset数量、设备活动busy并集、idle及gap median/p90/p99。归一按8个生成步骤，B8不会混用64个输出位置作分母。

busy/idle 窗口固定为 Trace 的 `contest_generate` 范围，包含其中日志/同步开销；仅统计单个显式设备的已捕获活动，不等同物理设备利用率。精确可识别重复记录去重并报告数量。设备累计Duration与busy并集分开；CPU runtime API并集与CPU Self也是不同口径。

## 5. 最新瓶颈排序与可分辨性

**Unknown：没有11e27f8的新采集，不能给出新排序。** 自动汇总先按已有归属统计输出实际模块类型Self、实际路径角色及Direct算子，最终需阅读本轮日志与Trace作判断：

- Attention/MLP/Linear/LayerNorm/activation：比较Self；Total包含后代，不跨父子相加。
- QKV/输出投影/MLP fc_in/act/fc_out：按实际模块路径核对。当前Attention输出线性实际为 `out_proj`；不能把MLP的 `fc_out`冒称Attention输出投影。
- QK/AV：无可靠独立范围时仍保留 `aten::bmm`，不按名称或异步设备时间区间猜测。
- scale/mask/softmax：展示可直接归属的ATen事件；没有独立语义范围时不把所有mul/add都标成scale、mask或RoPE。
- RoPE及布局：保留mul/add/cat/copy_/clone/contiguous/transpose原始算子。布局残留热点需关联真实模块再提出候选。
- decode bubble：现有Profiler未插入独立prefill/decode边界。本轮可报告最大的捕获空隙，不能自动认定其为decode bubble或给出Python/launch因果归因。

## 6. 与旧 integration/profile 的比较

grouped QKV已验证并合入是本轮输入事实，但新占比及新总收益仍需本轮数据。历史grouped QKV实验对照为前一优化入口，并非原始baseline；不能用其增量加到旧integration收益上。

旧integration总收益、QKV占Attention比例、输出线性比例、MLP排序、host launch相对占比及布局残留，都不能作为11e27f8的当前结论。旧Trace可用于历史描述；没有同环境匹配的前驱Trace时，grouped QKV前后占比变化的严格量化仍为Unknown。模块类型、采集覆盖率和窗口不匹配时不得直接比较数值。

## 7. 下一项候选与证据等级

当前没有数据支持指定P0；以下是待本轮证据审核的候选，不是最终排序：

|候选|暂定处理|升为P0所需证据|
|---|---|---|
|Attention QK/softmax/AV链融合或布局|P1 / Unknown|当前Direct热点、布局活动及可靠关联表明链是主要剩余开销|
|Attention out_proj（用户所指输出fc_out）|P1 / Unknown|实际角色Self在Attention线性中占主导；B1/B8分别检查|
|MLP / GEMM / activation|P1 / Unknown|新Trace中MLP及实际子模块成为最大设备计算热点|
|Host launch / Python / ATen dispatch|P1 / Unknown|API与idle关系支持进一步实验；计数升高或CPU满载本身不是根因|
|其它新热点|Unknown|由本轮原始算子/模块排名识别，不预设结论|
|固定solution 8880 + Python逐模块Tunable|Stop / 既有失败结论|不恢复该方案|
|直接合并FP16/BF16|Hold|独立low-precision-review尚在full-batch cross-generation precision boundary tracing|

若输出投影成为新热点，只建议“真实输入原生候选筛选 → 低开销接入 → 模型ABBA”的新路线。

Confirmed仅用于本轮实际观测并通过检查的事实；Inferred用于从热点推导的实验价值；Unknown用于缺数据、缺范围或缺可靠关联的部分。低精度仅保持并行研究状态。本轮结束不实施下一项优化。

## 8. 采集与重算交付

脚本：`tools/run_fp32_current_state.py`、`tools/fp32_current_worker.py`、`tools/summarize_fp32_current_state.py`。本地仅通过Python语法、CLI和合成数据检查（统计、区间并集、模块聚合、同次token位置记录、warmup排除、不一致立即中止）；未执行DCU推理。

将交付包上传服务器为 `/tmp/fp32-current-tools.tar.gz`。在服务器使用bash执行：

```bash
bash <<'BASH'
set -euo pipefail
cd /root/progen2-contest
# 检查当前状态；不要自动丢弃、stash或覆盖源码改动
git status
git branch --show-current
git fetch origin integration/fp32-optimized
git switch integration/fp32-optimized
git pull --ff-only origin integration/fp32-optimized
git rev-parse HEAD
test "$(git rev-parse HEAD)" = 11e27f85bf3e64202c0e3772bf19571eae762a28
# --keep-old-files会拒绝覆盖已有同名文件；失败时按实际冲突处理
tar --keep-old-files -xzf /tmp/fp32-current-tools.tar.gz
ls -lh tools/fp32_current_worker.py tools/run_fp32_current_state.py tools/summarize_fp32_current_state.py tools/qkv_combination_status.py tools/qkv_combination_worker.py
git status --short
mkdir -p data/fp32-current
SESSION_ROOT=$(mktemp -d data/fp32-current/batch.XXXXXX)
if python -u tools/run_fp32_current_state.py --output-root "$SESSION_ROOT" 2>&1 | tee "$SESSION_ROOT/driver.log"; then
  rc=0
else
  rc=$?
fi
printf '%s\n' "$rc" > "$SESSION_ROOT/driver-exit-code.txt"
tar -czf "$SESSION_ROOT.tar.gz" "$SESSION_ROOT"
printf 'ARTIFACT=%s.tar.gz\n' "$SESSION_ROOT"
exit "$rc"
BASH
```

启动器在成功采集后自动执行离线汇总；显式重算时使用本轮日志中的EXACT_RUN，不自动选择最新目录：

```bash
cd /root/progen2-contest
RUN=/本轮EXACT_RUN的完整路径
python tools/summarize_fp32_current_state.py "$RUN"
# 按本轮实际metadata.json父目录逐一检查B1/B8，不用历史目录
python tools/check_profile_accounting.py /本轮profile-B1/raw/实际目录
python tools/check_profile_accounting.py /本轮profile-B8/raw/实际目录
```

回传完整ARTIFACT包后，才能填充正式数值、审核实际Trace、完成P0/P1/Stop排序及最终报告。自动生成的report.md是复算材料，不伪装为人工完成的瓶颈结论。

## 9. 首次启动失败与恢复

用户回传的 `data/fp32-current/batch.wZP2y4.tar.gz` 是启动失败包：当时仍在 `codex/fc-out-perf-screen@84a962b`，跨分支 pull 无法快进，随后缺少 integration 的 `qkv_combination_status` 导致导入失败。未加载模型、未采集 DCU，不是精度或性能失败。原步骤漏写 `git switch`，已修正并将整个准备过程放入遇错即停的 bash 块。

首包还包含 macOS AppleDouble `tools/._*.py` 文件。新版交付包使用标准 tarfile 仅打入明确的四个常规文件，不携带 xattr 或 AppleDouble。已经解压首包的服务器无需再次解压：保留三个实际脚本，把三个明确的 `._` 文件移入本次失败数据目录备查，再切换并快进 integration 即可。若 switch 或 pull 失败，停止并依据实际输出处理，不 reset、stash 或强制覆盖。
