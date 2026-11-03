# `8900jE` 计时证据复核

## 证据定位

- 本地证据根目录：`/Users/hualaiwu/Documents/progen2_contest/data/data/torch-compile.compile-mlp.default.auto.8900jE`
- 日志记录的服务器结果目录：`/root/progen2-contest/data/torch-compile.compile-mlp.default.auto.8900jE`
- Commit：`d46ef3bfb226c879cf5294e67210b3dde2293f02`；Torch 2.4.1、HIP 6.1.25065；配置为 `compile-mlp/default/auto`。
- Baseline 和 Compile 的 `result.json` 均记录了这个 commit，且 `status=completed`。

下表根据两个 `result.json` 内每个负载的五次 `time_s` 测量计算。CV 明确定义为：**样本标准差 ÷ 样本均值**。耗时差值为 Compile 相对 Baseline；正值表示 Compile 耗时更长。

| 负载 (B/L/G) | Baseline：最小–最大 s；均值 s；CV | Compile MLP：最小–最大 s；均值 s；CV | 耗时差值 |
|---|---|---|---:|
| 1/32/256 | 9.0123–9.0289；9.0210；0.067% | 9.0078–9.0424；9.0166；0.164% | −0.05% |
| 8/32/256 | 8.9876–9.0042；8.9937；0.081% | 9.2925–9.3958；9.3235；0.446% | +3.67% |
| 4/32/512 | 18.0751–18.1190；18.0916；0.100% | 18.5361–18.7688；18.6383；0.554% | +3.02% |
| 4/512/64 | 2.3794–2.3829；2.3815；0.054% | 2.4219–2.4268；2.4249；0.085% | +1.83% |

Baseline 和 Compile 的全部 40 次测量均为完全一致。本轮各重复测量呈现该差异，尚未排除 Baseline→Compile 顺序引起的跨进程状态变化。B1 与 B8 的前缀长度和生成长度相同；两项 B4 负载的长度配置不同，不能用来单独归因于 batch。每组内 CV 较低描述的是该组重复值的离散程度，不能排除两个先后运行的进程之间存在状态变化。

## 编译时间与日志顺序

`diagnostic.json` 显示前两个负载的首次请求触发编译：load1 有 54 次后端调用、27 次重编译；load2 有 54 次后端调用、54 次重编译。两个请求各自后续的两次复用均没有新增后端调用。load3 和 load4 的三次请求都没有新增后端调用。这些记录支持每个负载首次调用后复用了已编译图。

正式 Benchmark 的 `benchmark-backend.json` 记录了 108 次后端调用，其中 81 次为重编译调用，覆盖 27 个编译入口。`benchmark.log` 中，Dynamo guard/重编译行出现在各负载第一条实测 `run 1` 之前：load1 在第 92 行输出 `run 1`，load2 在第 342 行，load3 在第 349 行，load4 在第 356 行。load3 和 load4 的 `run 1` 之前没有重编译日志。正式 Benchmark 流程每个负载先执行三次 warmup，再开始实测；日志顺序与诊断记录相符，说明编译发生在 warmup 阶段，并且后续实测复用了编译图。

但正式 Benchmark 的 `result.json` 没有逐测量轮次的后端调用计数。因此，单凭该 JSON 不能严格将每次后端调用分配到某个具体 warmup 轮次；编译日志先于 `run 1` 是日志顺序证据，不是对每个实测区间的逐轮计数证明。

正式进程 sidecar 的 `backend_compile_s` 累计为 25.776 秒。这是编译器回调累计耗时，不是 GPU Kernel 耗时、GPU 墙钟时间或 DRAM 流量。sidecar 为 108 次后端调用保存了 64 条 `frame_compilation_metrics`，记录条数少于后端调用数，不能用来完整拆分每一帧的编译耗时。

## Memory traffic 的证据边界

本轮只保存了一份 B1/L32、生成 8 Token 的 Profile。元数据显示捕获到 9,309 条设备活动，活动累计时长为 79,118.338 微秒。该数据不属于 B8 负载，也不是 HBM 字节计数或设备墙钟时间。Profile CSV 记录算子和设备活动的调用及耗时，没有记录 DRAM 读写字节数。因此，本轮 Profile 不能判断 B8 耗时差异是否由内存带宽造成。

## 证据文件索引与 SHA-256

以下路径相对于上面的本地证据根目录。SHA-256 用于识别本次复核读取的文件，并发现后续文件替换。

| 证据文件 | 用途 | SHA-256 |
|---|---|---|
| `commit.txt` | 本轮 Commit | `c668b8d6e19e6e173604aff60e0bad7cdd0f662e5d5ea941ae20e17336bcb972` |
| `configuration.txt` | Scope、mode、dynamic 设置 | `4d62a739eebf79ac2045bbca8c637bf47432c38a4f57cbe582b6b03f642ac44d` |
| `bench/baseline/20261029T023958Z-feat-torch-compile-_l0gktab/result.json` | Baseline 样本、一致率、Commit、环境和运行时间 | `c1554b9f66a436a37038ada1c82c467b5f6584d467d4a0bc98990b01b14e1da6` |
| `bench/compile-mlp/20261029T024522Z-feat-torch-compile-98c00bsh/result.json` | Compile 样本、一致率、Commit、环境和运行时间 | `97a29624e6e923c38beb7214fa88056e56fd528718ecf2c23b47062ff9c0aec5` |
| `benchmark.log` | warmup/实测日志及 Dynamo guard 日志；各负载 `run 1` 位于第 92、342、349、356 行 | `add3764583b39d790a01c022df0f32b91206af9080ff9484aedd1daa1dfd3d90` |
| `benchmark-backend.json` | 正式进程的后端调用及编译指标 | `62e27d7bb2cb438fa0d32e9bb2dfb0d052dc68f3ff2d55fd7e973effdaa7bb09` |
| `diagnostic.json` | 每负载首次/复用请求的计数和耗时 | `2edde8cb4b6a27d47c8bac78cb6533cdde71135311e71b12f29274b1a53b8c58` |
| `diagnostic-backend.json` | 独立诊断进程的后端事件及编译时间 | `3f141d9d0ceed9f4210798ce0136aa3bb7c5e311c07a583b6438aa71beb09055` |
| `profile/20261029T025130Z-feat-torch-compile-l6fp74o4/metadata.json` | Profile 负载、阶段、设备活动计数和时长 | `cad50b12c635579d562b01b537f666015a34fda6f6a4f174ebfaa44e1804018e` |
| `profile/20261029T025130Z-feat-torch-compile-l6fp74o4/load1_b1_l32_g256.csv` | B1/8 Token 的算子 Profile 表 | `d9636aff4bb2e2c13547b079488aafd5d1f1916b5cfd0904bd5c143cbdfbd24a` |
| `profile/20261029T025130Z-feat-torch-compile-l6fp74o4/load1_b1_l32_g256.device.csv` | B1/8 Token 的设备活动名称、调用数和时长 | `758124b59290f6ca80bdd34fcabf5f2538afb07d24cdff90a1f60e00e6cf66b6` |

不要将嵌套 Profile 事件相加当成墙钟耗时，也不要把活动时长解释成 DRAM 字节。本轮没有 B8 Profile 或硬件内存计数器样本。
