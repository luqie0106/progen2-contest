# B1 CPU/HCU 首轮证据（2026-10-30）

数据：`pair.mpW1Vc`，提交 `31b0a45`，`exp/rope-sdpa`。同一提交、干净工作区、同一
Torch 2.4.1 / HIP 6.1 环境。两版均为 FP32、原生 QKV 布局；单负载 B1/L32、8 Token，
仅代表 Prefill 和初始 Decode，不是完整 Benchmark。

## 无采集对照

三次正式输入生成中位数：

| 指标 | Baseline | RoPE+SDPA |
|---|---:|---:|
| 墙钟 | 282.151 ms | 239.160 ms |
| 主线程 CPU 秒 / 墙钟 | 99.23% | 99.03% |
| Python 采样相对无采集墙钟 | 1.007x | 1.012x |
| Profiler 相对无采集墙钟 | 1.581x | 1.637x |

短窗口墙钟下降 15.24%。进程 CPU 时间与主线程 CPU 时间几乎相同，消耗主要集中在一个
逻辑 CPU，不是整个节点满载。affinity 为 16 个逻辑 CPU（64–79），OMP/MKL/OpenBLAS
均固定为 1；interop 配置为 128 并不代表 128 个工作线程在忙。
未设置 HIP/CUDA launch blocking 或 AMD serialize 环境变量。

带轻量根模型 Hooks/Python 栈采样的阶段墙钟：Prefill 35.288→31.234 ms，
7 步 Decode 合计 247.493→205.777 ms。两阶段主线程 CPU 时间都接近其墙钟。
采样分别取得 55 / 47 个 Python 栈，存在 GIL/native 偏差，不能用样本占比解释 CPU 时间。

## 采集时间线

| 指标 | Baseline | RoPE+SDPA |
|---|---:|---:|
| 生成观察窗口 | 446.178 ms | 391.485 ms |
| 设备 Kernel 活动数 | 10,218 | 9,948 |
| Prefill owned Kernel 数 | 1,275 | 1,383 |
| 每步 Decode owned Kernel 数 | 1,274 | 1,220 |
| Kernel 区间并集 | 78.707 ms | 76.610 ms |
| 所有已捕获设备活动区间并集 | 82.338 ms | 77.644 ms |
| Kernel 时间线空档比例 | 82.36% | 80.43% |
| 间隙后才开始下一次 Launch API：间隙数占比 | 84.78% | 86.70% |
| 上述类别占 Kernel 间隙累计时长 | 97.91% | 97.83% |

所有已捕获设备活动都能关联唯一 CPU runtime；未发现身份字段缺失或生成范围外活动。
完整归属不证明采集器无丢失。以上空档比例属于受明显扰动的采集时间线，不是正常推理
或 HCU 硬件空闲率；不能用它直接计算理论加速上限。

Kernel 数仅下降 2.64%，设备 Kernel 累计时长仅小幅下降，而无采集主线程/墙钟明显缩短。
结合多数间隙发生后下一次 API 才调用，证据支持优先调查主机提交/算子调度，但不单独证明
Python、GIL、ATen 或 HIP driver 中的哪一层占主导，也不能排除 native 忙等。

## 收益来源与剩余线索

- RoPE 表缓存消除了 forward 内 216 次 CPU→设备频率表上传及 sin/cos 生成；
  `hipMemcpyWithStream` 从 218 次降为仅输入/输出的 2 次。不能只把收益解释为减少 Kernel 数。
- 实际 SDPA 为 `aten::_scaled_dot_product_attention_math`（216 次），不是 Flash 融合路径。
  Prefill Kernel 数反而增加；Decode 的启动规模仍约每层 45 个 Kernel。
- 优化版 Python 栈中多次停留在 `transformers/activations.py` 的逐算子 GELU、RoPE 应用
  和 Linear/SDPA 调用处，提示这些路径可作为融合候选；不代表其数学计算已是设备瓶颈。
- 优化版 Profiler 末尾一次 CPU 输出复制调用为 12.296 ms，最后设备活动到观察窗口结束
  相隔约 12.529 ms。该异常只见于此采集，不能当作正常生成的稳定输出成本。
- 首轮采集时服务器没有 py-spy/perf，当时的 Python 栈不包含 native CPU/HIP 栈。没有显存带宽计数器，
  当前数据不能区分设备计算吞吐与带宽瓶颈。

## 补充：逐 Token CPU 分项边界

无采集实测主线程 CPU 时间，按 8 个生成步平均为 Baseline 34.99 ms/步、RoPE+SDPA
29.60 ms/步（含 Prefill 与请求首尾）。轻量采样的 Decode forward 主线程 CPU 为
34.93→28.99 ms/步；这是实际 CPU 秒，不能与下面另一趟 Profiler 的范围墙钟混算。

排除最后 Token 的一次性输出/同步尾部，6 个初始 Decode 步的互斥范围墙钟平均值：

| 主线程范围墙钟 (ms/步) | Baseline | RoPE+SDPA |
|---|---:|---:|
| ATen 范围扣除内部 runtime | 29.32 | 26.12 |
| HIP runtime，扣除同步/阻塞复制 API | 6.60 | 6.34 |
| 同步/阻塞复制 API | 2.27 | 0.00 |
| 未标记范围 | 17.54 | 14.45 |
| 合计 | 55.73 | 46.92 |

这些不是 Python / Dispatcher / HIP / 等待四类实际 CPU 消耗。ATen 范围含 native
包装、TensorIterator 和分配器；未标记范围含 Python、其他 native/框架代码及采集开销；
同步调用也可能消耗 CPU 或忙等。四类精确 CPU 时间保留未知，不把缺项强行凑为 100%。
当前已有 Trace 可通过 `tools/cpu_token_budget.py <pair目录> --pair` 离线补算，无需重跑 HCU。

## 补充：首次 py-spy native 采样

服务器提交 `a21ed32`、py-spy 0.4.2 的目录
`data/pyspy/20261030T030644Z-exp-rope-sdpa-5oi81hl_`：native smoke 通过；
Baseline control 完成 35 次请求，native worker 完成 8 次请求，逐次均为 8/8 字符一致。
两组请求墙钟中位数为 283.48 / 1300.49 ms，采样/对照约 4.59 倍；
主线程 CPU 秒中位数除以 8 个生成步为 35.14 / 35.03 ms。不能将采样后的墙钟当作正常性能。

py-spy 保存 3527 个样本并记录 232 次采样错误，随后报 `No child process (os error 10)`；
主流程保留 failed 状态，未运行 RoPE+SDPA。生成标记内有 1034 个样本，
其中 Prefill 92、Decode 939、生成外围 3。栈可见 Dispatcher、TensorIterator、HIP launch、
rocBLAS/Tensile 等路径，但还含仅地址/共享库名的帧，且采样有扰动与错误；
不能据此换算四类精确 CPU 消耗或作两版性能比较。

## 下一步

四负载两轮完整 Benchmark 已在 `20261029T094230Z-exp-rope-sdpa-h_3vosrq` 中完成，
B8 短 Trace 和 16 Token 模块数据也已存在，不重复安排这些测试。
当前基于已有 Trace 检查 Launch API 与提交间隔，结果见
[KERNEL_LAUNCH_FINDINGS.md](KERNEL_LAUNCH_FINDINGS.md)。MLP 原生融合由队友负责，
本线关注主机提交路径，不重复实现该融合；HIP Graph 的形状和状态约束仍需单独验证。
不因 interop=128 或 CPU 约 100% 直接增加线程，不恢复 KV 连续性实验，不据此宣布
Linear/MLP 的纯计算或显存带宽已经成为主瓶颈。

离线重算曾因服务器/本地 Python 的浮点求和实现差异误报失败：Decode CPU 范围累计时间
`388624.00200000004` 与 `388624.002` us，相差约 `5.8e-11` us。校验现允许极小浮点舍入
差异，计数、字段集合等仍严格检查；现有 B1 数据不需要因此重跑。
