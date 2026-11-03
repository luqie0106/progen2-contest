# Baseline / RoPE+SDPA CPU/HCU 时间线诊断

性能参考为 `exp/rope-sdpa` 的 `rope_sdpa` 入口；原 Baseline 为对照。此阶段停止 KV
连续性改动。已完成的 KV 结论保存在 `exp/kv-rope` 的 `docs/KV_LAYOUT_FINDINGS.md`。
本工具不修改模型、公共测试器、Benchmark 或原 Profiler 的采集/归属算法。

四负载 Benchmark、B1 阶段 Trace、B8 短 Trace/模块数据已有。当前优先复用这些数据，
Launch API 与设备空档交集的离线结论见 [KERNEL_LAUNCH_FINDINGS.md](KERNEL_LAUNCH_FINDINGS.md)。
下方采集命令保留作复现入口，不代表应重新运行已有实验。

## 同输入独立采集

每个作品/负载在独立进程中运行，默认只生成 8 Token（包含完整输入的 Prefill）：
它只覆盖开头的 Decode，不证明中后期长历史的归因。

1. 初始化与一次短窗口预热。
2. 三次无 Hooks、无 Profiler、无 Python 栈采样的同步生成对照。记录墙钟、进程 CPU 秒和
   主线程 CPU 秒；CPU 秒/墙钟按一个逻辑 CPU 归一化，不是整机 CPU 百分比。
3. 一次 Python 栈采样生成。仅加根模型阶段 Hooks，以 5 ms 目标间隔读主线程 Python 栈；
   另记 Prefill/Decode 主线程 CPU 时间。采样线程本身和 Hooks 有开销，因此单独记录耗时。
   采样需获取 GIL，不能将栈样本比例当作 CPU 时间占比，也不能解析 native/HIP 内部栈。
4. 一次 CPU+DCU Profiler。仅标记根模型的 Prefill/逐步 Decode，显式导出短 Trace。
   不在 Token 之间添加设备同步；`timeline.generate` 范围包含末尾设备同步。
5. 原始算子 CSV、排除已知范围标注的设备 CSV、时间线分析及版本/环境检查。

每个生成均核对短窗口字符参考，不用该一致率替代完整负载。原始 Trace 保留 CPU runtime、
设备 Kernel、拷贝和阶段范围；`--with-stack` 可显式请求 ATen 源码栈，但厂商构建可能返回
空栈，结果会记录实际非空数量。默认不打开，避免叠加额外栈采集成本。
`--modules` 可另做同配置模块诊断，默认关闭；不可混合两种设置比较时间线空档。

## 指标口径

- 主机 Kernel Launch API 与 Graph Launch API 按确切白名单分别计数，均不等于设备 Kernel 数。
- 全局观察窗口是显式 `timeline.generate` CPU 范围，使用 Trace 对齐后的时钟。
  Kernel 忙碌时间对同一设备的所有 stream 执行区间求并集并裁剪到窗口。
  `kernel_timeline_idle_ratio = 1 - kernel_busy_union / observed`。
- 同时报告包含 memcpy/memset 的设备活动区间并集；Kernel 间做拷贝不等于设备完全空闲。
- 每条设备活动通过显式 correlation 关联到唯一 CPU runtime，再根据同线程、同步的显式
  forward CPU 范围确定 Prefill/Decode。绝不按 GPU 执行时间落在哪个 CPU 阶段内猜归属。
  缺失/歧义关联保留 `unattributed`，其他 CPU 线程的阶段归属保留未知。
- 阶段窗口为该阶段关联设备活动的首尾包络，排除包络之外的首尾主机时间。窗口内设备忙碌
  并集仍包含其他阶段/选 Token 活动，不能把交错的 GPU 工作算为空闲；另列 owned 数量/时长。
- 根模型 forward 不包含外层 Token 选择和输出转换，后者明确归为 `outside_forward`。
- 密度同时报告每生成步 `K/G` 和每生成字符 `K/(B*G)`；Decode 阶段用 owned Kernel 数除以
  `G-1`，Prefill 用一次 forward。缺失活动身份字段时不虚构唯一计数和密度。
- 设备间隙报告下一次 Launch API 是在间隙开始后才调用，还是此前已返回。前者只是可能的
  提交滞后线索，不证明 Python/CPU 因果；复制、同步、依赖和设备调度均需结合 Trace。
- API 返回到 Kernel 开始的时间差保留正负号；Kernel 可以在 Launch API 返回前开始，
  该指标不是纯队列延迟。
- `complete` / 离线重算通过只覆盖已捕获数据，不能证明采集无丢失，更不是 HCU 硬件利用率。
  本工具不采集显存带宽/计算吞吐计数器，不能仅靠时长区分计算与带宽瓶颈。

阶段日志和元数据记录 UTC 起点，明确区分生成、Profiler stop/collect、Trace 导出和离线分析；
CPU 100% 若发生在后面几个阶段，不能计为生成瓶颈。记录线程环境、CPU affinity、
阻塞/串行化环境变量及 py-spy/perf/hy-smi 的可用路径，不自动更改线程数或运行特权采样器。

## 服务器完整命令

保持 checkout 不变，同一 DCU 不并发其他实验。脚本源版本变化会标失败，配对检查还会
拒绝不同提交、分支、线程环境、设备或采集配置。默认小窗口，不是完整 Benchmark：

```bash
bash <<'BASH'
set -e
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/rope-sdpa
git pull --ff-only origin exp/rope-sdpa
ls -lh tools/sample_cpu_hcu.py tools/timeline_report.py rope_sdpa/solution.py

export PROGEN_ATTENTION_BACKEND=sdpa-auto
export PROGEN_QKV_LAYOUT=native
mkdir -p data/cpu-hcu
CPU_HCU_RUN=$(mktemp -d "$PWD/data/cpu-hcu/pair.XXXXXX")
echo "本轮输出：$CPU_HCU_RUN"
for load in load1_b1_l32_g256 load2_b8_l32_g256 load3_b4_l32_g512 load4_b4_l512_g64
do
  for variant in baseline rope_sdpa
  do
    python -u tools/sample_cpu_hcu.py --submission "$variant" --load "$load" \
      --tokens 8 --output-root "$CPU_HCU_RUN/$variant/$load"
  done
done
python tools/timeline_report.py "$CPU_HCU_RUN" --pair
BASH
```

回传整个本轮目录，包含 `comparison.json`、各次 `metadata.json`、`python-stacks.json`、
`timeline.json`、`timeline.trace.json`、原始算子和设备 CSV。
离线命令会重新计算每份 Trace 指标并与保存的 JSON 对照，检查所有生成的一致率和配对配置。
单次复查：`python tools/timeline_report.py /本轮某次确切采集目录`。
`partial` 仍须检查缺失/歧义/身份字段计数，不因重算通过而变成完整归属。

## 逐 Token 主线程范围预算

每次新采样还保存 `cpu-token-budget.json`。已有目录可离线补算，无需重跑 HCU：

```bash
python tools/cpu_token_budget.py /本轮确切pair目录 --pair
```

每个 Token 从本次 model forward 开始至下次 forward 开始；最后一个包含输出转换与最终同步。
输入准备单列，最后 Token 的请求尾部也单列（已包含在最后 Token，不能重复相加）。
分别报告首 Token、全部 Decode、排除最终 Token 的 Decode 平均值，避免一次性输出开销污染稳态。

范围按同步/阻塞复制 API > 其他 HIP runtime > ATen > 未标记范围的优先级求互斥区间，
嵌套 ATen 与内部 HIP 调用不重复记账。它们是主线程调用墙钟，不是四类实际 CPU 时间：

- ATen 去掉 runtime 的范围还含 TensorIterator、分配器及 native 包装，不能改名为 Dispatcher。
- 未标记范围含 Python、框架/native 未标记代码、调度失去 CPU 和采集开销，不能全称为 Python。
- 同步 API 时长含实际工作、阻塞或忙等，不能全称为同步等待。
- 四类精确 CPU 消耗明确保留 null；另给无采集实测主线程 CPU 秒/生成步，以及轻量采样中
  Prefill/Decode forward 的主线程 CPU 秒/步。不得用这些值缩放 Profiler 分项伪造归属。

精确区分 Python / Dispatcher / HIP runtime / 等待，还需要 native CPU 栈或 off-CPU 证据。
首轮服务器尚无 py-spy/perf；该轮 Python 栈不能代替 native 栈。安装后的流程见下节。

## 已安装 py-spy 后的独立 native 采样

用户已在 `/opt/conda` 的 Python 3.10.16 环境验证 `py-spy dump --pid` 能读 Python 栈。
`tools/sample_pyspy.py` 另做原生采样验证和 Baseline / RoPE+SDPA 对照：

1. 脚本启动 OpenSSL PBKDF2 小进程，再用 py-spy `--pid --native --idle` 附加并记录 speedscope。
   必须在明确的 smoke 函数范围里观察到 crypto/PBKDF 原生帧；仅能读 Python 栈不算通过。
   不通过即停止，保留日志和原始文件，不自动退回 Python-only 结果。
2. 两个版本各有一个独立 control 进程和一个由脚本启动、py-spy 按 PID 附加的 native 采样进程。
   每个进程加载模型、短窗口预热 3 次，再运行默认 10 秒的重复真实短窗口生成。
   对照和采样使用相同的根 forward 函数标记包装，不运行 Torch Profiler 或内部栈采样线程。
   采样 worker 在预热后通过就绪文件和 stdin 等待；父进程确认 py-spy 已构造采样器，
   才发送生成启动信号。就绪等待有超时，不自动重试。
3. 每次生成核对字符参考，记录墙钟与主线程/进程 CPU 秒；比较 native 采样对延迟的扰动。
4. 新流程在加载/预热后附加；原始 speedscope 仍可能含握手、校验及退出样本，
   旧流程的原始文件还包含加载/预热。离线仅保留 `pyspy_generation_window` 帧下的样本，
   输出 `generation.speedscope.json`。Prefill/Decode 由两个明确的 Python 函数帧标记区分，
   其余生成外围工作保留 `generation_other`，不与另一趟 Trace 按时间戳猜测对齐。

不使用 `--gil`，避免丢失释放 GIL 后仍在运行的 C/C++ 扩展。`--idle` 保留等待栈，
因此样本出现次数不是实际 CPU 秒，也不是四类 CPU 消耗百分比。报告的 native 符号族
提示可重叠；不能把整个 libtorch 栈归为 Dispatcher，也不能把同步符号全当作阻塞等待。
无可识别 native 帧时标为 `unresolved`；仅识别到 native 帧而未匹配符号族时标为
`native_frames_without_recognized_families`。native 帧计数可以包含只有共享库名的帧，
不保证每帧都解析出了函数符号；py-spy 也不覆盖所有纯 native worker 线程。
参考：[py-spy 官方说明](https://github.com/benfred/py-spy#can-py-spy-profile-native-extensions)。

此前 `pair.mpW1Vc` 的离线 Token 预算可稍后补算，不是本次采样前置条件。

2026-10-30 的首轮 py-spy 0.4.2 运行在 Baseline worker 完成后，保存了 3527 个样本，
随后报 `No child process (os error 10)`，主流程按失败停止，尚无 RoPE+SDPA 采样。
上游 0.4.2 在启动子进程的路径中于采样结束后调用 `try_wait()`；新的 PID 附加路径
避开该回收步骤，由脚本单独检查 worker 和采样器退出码，任何非零值仍失败，
不靠忽略 ECHILD、自动重试或 Python-only 降级继续。
参考：[py-spy 0.4.2 入口实现](https://github.com/benfred/py-spy/blob/v0.4.2/src/main.rs#L380-L438)。
此修改本地通过模拟采样器与真实子进程的生命周期检查；真实 native/DCU 验收仍需服务器重跑。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/rope-sdpa
git pull --ff-only origin exp/rope-sdpa
ls -lh tools/sample_pyspy.py tools/report_pyspy.py rope_sdpa/solution.py
py-spy --version
export PROGEN_ATTENTION_BACKEND=sdpa-auto
export PROGEN_QKV_LAYOUT=native
python -u tools/sample_pyspy.py --submission both --load load1_b1_l32_g256 \
  --tokens 8 --seconds 10 --rate 100
```

入口自动做离线配对检查。回传打印的整个本轮 `data/pyspy/<唯一目录>`，包含
manifest、smoke、各进程 worker.json、原始/过滤 speedscope、栈摘要、对照汇总及日志。
源码记录同时保存 Git 提交/差异指纹与本次两个 py-spy 执行脚本的内容指纹。
单独复核：`python tools/report_pyspy.py /本轮确切目录`。
若 native smoke 失败，先回传该目录和 `native-smoke.log`，不要把 Python dump 成功当作
native 栈可用。失败/Ctrl+C 时只终止本工具创建的子进程组，不影响其他进程。

## 本地检查

```bash
python tools/check_cpu_hcu_timeline.py
python tools/check_cpu_hcu_capture.py
python tools/check_cpu_token_budget.py
python tools/check_pyspy_sampling.py
```

时间线和 Token 报告检查使用合成 Trace；capture 检查使用本地 CPU Torch 验证
Hooks、Python 栈与 CPU 时间记录。py-spy 检查使用合成 speedscope 和模拟 worker，
验证阶段过滤、native smoke 判定、独立进程命令、生成标记、输出失败及入口恢复；
附加模式另用本地真实子进程及模拟采样器验证握手、退出码与失败清理。
不验证真实 ptrace/native 栈或 DCU 运行。
两者都不证明真实 HIP 采集或性能。拿到实际数据后，先评估采集相对无采集对照的扰动，
再决定减少 Launch/融合/HIP Graph、MLP/Linear，或是否需要额外硬件计数器。
