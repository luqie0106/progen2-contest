# 四组短窗口时间线对照

目标：对比 baseline、SDPA Auto、compile MLP、combined 的 CPU Runtime API、
捕获到的设备活动间隙和原始 Kernel 耗时，调查减少 Kernel/流量却未普遍加速的原因。
不预设带宽、CPU 调度或某个矩阵 Kernel 已构成瓶颈。

## 实现范围

- run_timeline.py 调用现有 profile_inference.py，不改变采集框架、归属算法或模型。
- 显式要求 --trace，默认单负载 B1、8 Token，CPU+DCU、关闭模块 Hooks。
- 每组/每负载独立进程、独立编译缓存。复用现有一次预热，再运行一次不带 Profiler 的
  正式输入短窗口，之后采集相同输入；分别保留两次一致率和编译记录。
- 默认四组；可用 --group 单独选择。B8 用 --load load2_b8_l32_g256 显式选择。
- 不启用 rocprof 或硬件计数器，不重跑完整 Benchmark，不自动重试。
- 输出位于项目 data/timelines/ 的新目录，包含原始 Trace、算子 CSV、设备 CSV、
  metadata、编译事件、阶段日志、配置、提交和 SHA-256 文件清单。

## 时间线报表

timeline_report.py 离线读取已有 Chrome Trace，不增加推理。它按实际观察到的 Kineto
类别 kernel / gpu_memcpy / gpu_memset 统计设备活动，排除 gpu_user_annotation 和 flow。
其他类别保留类别计数，不凭名称识别为 Kernel。无 Kernel 则 unavailable，运行入口报错。

每设备分别合并所有 stream 的活动区间，内部 gap 是相邻合并区间之间的空隙。
重叠活动只计算一次，拷贝和 memset 也视为设备活动，不把等待拷贝误标为无活动。
范围只涵盖首个到最后一个捕获到的活动；不含头尾等待，不等于整个生成窗口利用率。
无法从一段 gap 单独断言 CPU 提交慢、设备闲置或调度根因，采集本身也会扰动提交节奏。

CPU Runtime API 按实际 API 名称统计调用次数和时长分布；每线程的 API 时间取区间并集。
它不是 CPU 算子 Self，也不是完整 Python/CPU 开销；不能把不同线程或嵌套作用域直接相加。
保留原有算子 CSV，供后续结合 Runtime API 与设备时间线分析。

只有 kernel.args.correlation 与唯一 Runtime API correlation 一致、且 API 为 launch 时，
才计算 Kernel 开始与 API 开始/结束的时间差。不使用 External id、Kernel 名称或
邻近时间猜测关联；缺失/歧义/非 launch 各自计数，给出唯一关联覆盖率。
该差值包含排队、并行执行和时钟对齐因素，不称作纯启动开销；负差值保留，不钳制。
不新增模块归属，不把这些关联结果与已有模块 correlation 算法混合。

reports/<group-load>/ 下保存：

- timeline.json：设备活动并集、间隙、Runtime 线程并集、correlation 覆盖及差值分布。
- kernels.csv：完整原始 Kernel 名称、调用次数、累计 Duration、均值/中位数/p95/最值。
- runtime.csv：完整 Runtime API 名称及同口径统计。
- gaps.csv：所有内部间隙的开始、结束和长度，按长度降序。

累计 Duration 有重叠，不能当作设备墙钟；短窗口包含 prefill，不独立归因 decode。
unprofiled_wall_s 只是单次短窗口诊断，不替代多轮完整 Benchmark。
Trace 时长不能与另一轮硬件计数器字节数拼接计算带宽。

## 服务器运行

```bash
cd /public/home/xdzs2026_b0651/progen2-contest
git status
git branch --show-current
git pull --ff-only origin exp/sdpa-compile-mlp
ls -lh tools/run_timeline.py tools/timeline_report.py tools/profile_inference.py

# 四组，单负载 B1，8 Token，明确导出短窗口 Trace
python tools/run_timeline.py collect --trace
```

需要 B8 时显式指定：

```bash
python tools/run_timeline.py collect --trace --load load2_b8_l32_g256
```

结束时自动离线汇总。再次汇总只对本次实际目录运行：

```bash
python tools/run_timeline.py summarize /本次打印的实际完整目录
```

本地检查：python tools/check_timeline_report.py、python tools/check_profile_inference.py。
模拟检查不证明厂商 Kineto 本轮能正确采集所有事件，真实 DCU 结果仍由用户回传核查。
