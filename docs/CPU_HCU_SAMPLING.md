# Baseline / RoPE+SDPA CPU/HCU 时间线诊断

性能参考为 `exp/rope-sdpa` 的 `rope_sdpa` 入口；原 Baseline 为对照。此阶段停止 KV
连续性改动。已完成的 KV 结论保存在 `exp/kv-rope` 的 `docs/KV_LAYOUT_FINDINGS.md`。
本工具不修改模型、公共测试器、Benchmark 或原 Profiler 的采集/归属算法。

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
当前服务器没有 py-spy/perf；现有 Python 栈不能代替 native 栈。

## 本地检查

```bash
python tools/check_cpu_hcu_timeline.py
python tools/check_cpu_hcu_capture.py
python tools/check_cpu_token_budget.py
```

前者使用合成 Trace；后者使用本地 CPU Torch 验证 Hooks、Python 栈与 CPU 时间记录。
两者都不证明真实 HIP 采集或性能。拿到实际数据后，先评估采集相对无采集对照的扰动，
再决定减少 Launch/融合/HIP Graph、MLP/Linear，或是否需要额外硬件计数器。
