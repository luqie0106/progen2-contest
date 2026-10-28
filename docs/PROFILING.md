# 测试记录与性能分析

## 每次测试保存独立记录

服务器使用只读部署密钥即可拉取代码。根目录 `data/` 被 Git 忽略；每次执行下列命令会在 `data/runs/` 下新建带 UTC 时间、分支名和随机后缀的目录，避免后续测试覆盖之前的记录：

```bash
bash run_recorded_test.sh baseline
bash run_recorded_test.sh submission
```

也可以传入其他作品目录。每次目录包含 `run.log`、`metadata.txt`（提交号、工作区状态及退出码），成功时还有测试器原始 `result.json`。失败时保留本轮日志，不使用旧 JSON。脚本调用原有测试入口，因此依然会检查环境并运行作品的可选 `build.sh`。正式提交时，按比赛说明从对应两次运行中复制 JSON 和完整日志并改成规定文件名。

这些文件只保存在服务器本地，不会上传或自动备份。删除服务器目录、清理忽略文件（如 `git clean -fdx`）或未来上游开始跟踪同名路径仍可能造成冲突或丢失；请另行备份重要记录。模型权重不在仓库中，需在服务器另行放到题目包要求的位置。

## 多轮预热及时间、一致率测试

```bash
python tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5
python tools/benchmark_inference.py --submission submission --warmup 3 --repeat 5
# 可选：只运行指定负载；--load 可重复指定
python tools/benchmark_inference.py --submission baseline --warmup 2 --repeat 3 --load load1_b1_l32_g256
```

`--warmup` 是**每个负载**预热调用次数（允许为 0），`--repeat` 是每个负载正式计时次数（至少 1）。预热使用题目包的预热输入，每次调用独立；正式运行使用固定测试输入，每次独立生成，测量前后同步 DCU，并逐字与 FP32 参考比较。输出逐次时间、相同字母数及一致率，而非生物学准确率。结果保存在 `data/benchmarks/` 的独立目录中，目录带 UTC 时间和分支名，JSON 同时记录完整分支名及提交号；每次成功运行后更新 JSON，若中途失败，保留已完成的记录和异常。运行前须自行准备环境及必要的 `build.sh` 构建，此脚本不自动构建。

这是开发期间的多轮诊断工具，不是比赛规定的一次预热、一次计时的正式记录。正式提交仍用上面的 `run_recorded_test.sh`；不能从多轮中挑选各负载最优值拼成正式成绩。

## 算子级 profiler

在与测试相同的 DCU/PyTorch HIP 环境运行。若作品需要 `build.sh`，先在计时外构建。Profiler 不改动比赛测试器、Benchmark、FP32 基线和 `generate(prefixes, max_new_tokens)` 接口。原命令保持默认的完整生成、CPU+DCU 采集、模块 forward 标注；`--load` 可重复指定。`--trace` 仅控制额外文件导出，去掉它仍会采集底层 CPU/DCU 事件。

```bash
# 保留旧行为；完整负载可能产生大量事件
python tools/profile_inference.py --submission baseline
# 推荐从单负载短窗口开始；包含 prefill 和开头的 decode，不是独立 decode 采样
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 --no-module-scopes
# 完整 Chrome trace 是可选高级功能
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 --no-module-scopes --trace
```

`--profile-tokens N` 必须为正数且不超过所选各负载的原始生成长度。该选项同时缩短本工具的预热、可选未采集对照和被采集调用；不修改输入文件。短窗口标为 `short_window_diagnostic`，仅逐字比较参考序列的前 N 个新字母，不能作为完整比赛负载的一致率或成绩。原始完整参考仍使用原有校验函数验证。未指定此参数时完整生成和一致率口径保持不变。暂不在模型内部插入 prefill/decode 边界，以保持公共接口和计算逻辑不变。

### 三组独立进程对照

先使用相同的输入、Token 数与预热，在独立进程中依次运行以下三组。CPU-only 指只采集 CPU 活动，模型仍在 DCU 上运行并同步；无需设备采集支持，不能将其 CPU 时间解释为 DCU Kernel 时间。

```bash
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 --measure-unprofiled --activities cpu --no-module-scopes
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 --measure-unprofiled --activities cpu+cuda --no-module-scopes
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 --measure-unprofiled --activities cpu+cuda --module-scopes
```

先比较三组 `phase_times_s` 的 `generate`、`dcu_synchronize`、`profiler_stop_and_collect`、`key_averages`，再视结果逐步增加 Token 数。第一组正常而第二组变慢，支持进一步检查设备采集路径；第二组正常而第三组变慢，支持进一步检查 Hooks 和模块事件数量。单次差异只能提供线索，需重复同配置并检查设备负载，不能只凭 ROCTracer duplicate-flow 警告或主线程满载断定根因。不要把本工具变更 CPU 线程数作为解决方案。

`--measure-unprofiled` 在预热后、安装模块 Hooks 和启动 profiler 前，对相同正式输入和相同 Token 数额外执行一次同步生成。记录 `unprofiled_wall_time_s` 和独立一致率；这只是单次同窗口诊断对照。`profiled_to_unprofiled_wall_ratio` 是带采集与未采集的生成加结束同步时间比值，并非纯采集器成本：还受缓存、日志及运行噪声影响。它不包含 profiler 启停、聚合和导出的耗时；这些开销在阶段时间中单列。正式性能判断继续使用原命令完整负载：

```bash
python tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5
```

### 阶段日志与诊断产物

每个阶段在进入前立即 flush `BEGIN`，退出后立即 flush `END` 和耗时。`metadata.json` 在进入阶段前保存 `current_phase`、`phase_started_utc`，完成后保存 `phase_times_s`。阶段包括能力检查、加载、预热、准备/同步、Profiler 构造、启动、生成、结束同步、停止和收集、输出校验、`key_averages()`、CSV 写入、设备事件导出以及可选 Trace 导出。若长时间无输出，最后的 BEGIN 和 JSON 阶段即为定位依据。同步时长仅代表调用处等待时间；`generate()` 本身也可能同步，例如基线末尾的 `.cpu().tolist()`。

正常完成记录 `status=completed`；Python 异常或 Ctrl+C 记录 `status=failed`、失败阶段、异常和 traceback，并以异常退出。强制 kill 或原生代码永久阻塞不能执行清理，JSON 将保留 running 和最后阶段，不能当作已完成结果。日志/JSON 写入有额外诊断开销，阶段时间并非纯算子耗时。

输出位于 `data/profiles/` 的独立目录，包含：

- `metadata.json`：环境、Torch/HIP 版本、编译配置、Kineto 可用性、支持的活动、命令参数、阶段状态和一致率。支持列表并不能证明当前厂商构建的设备采集运行正常；需检查实际结果。
- `<load>.csv`：PyTorch `key_averages()` 的全部聚合事件，调用次数、CPU 与设备 self/total 微秒和百分比，按设备 self 时间排序。旧版 `*_cuda_time_total` 属性也被兼容。CPU-only 模式的设备列留空。
- `<load>.device.csv`：仅 CPU+DCU 模式输出，按实际设备事件名称汇总次数和区间时长，按总时长排序。仅接受 profiler 标为 CUDA/HIP 的原始事件，包含 Kernel，也可能包含拷贝等设备活动；不是 CPU 算子的设备归属估计。无设备事件时仅有表头并显式警告，`device_activity_status=unavailable`。
- `<load>.trace.json`：仅 `--trace` 时导出，使用 Chrome `chrome://tracing` 或兼容查看器打开，可能很大且导出很慢。

`profiled_wall_time_s` 是带 profiler 的生成加结束同步时间（不含阶段日志写入间隙），不是普通推理成绩；具体阶段耗时见 `phase_times_s`。设备归属时间为零或缺失时记录 `device_timing_status=missing_or_zero` 并警告；CPU-only 时标为 `not_requested`。存在算子设备归属时间但没有原始设备事件，也不能据此宣称捕获了 Kernel Trace。请求的设备活动不受支持时直接报错并保存环境诊断，不静默降级，也不使用 CPU 耗时补设备列。

默认模块范围如 `module::transformer.h.0.attn [ProGenAttention]`，名称以实际模型为准。Hooks 仅作用于通过 `nn.Module.__call__` 执行且暴露为 `solution.model` 的模块；不可识别时明确警告。`--no-module-scopes` 关闭，`--module-scopes` 显式开启。模块设备归属依赖厂商 PyTorch/Kineto 版本，模块 self 为零不表示没有设备计算。self 扣除子事件，total 包含子事件；CPU 和设备百分比分别以全部事件的对应 self 时间和为分母。total 有嵌套，不能跨行相加作为墙钟时间；并行设备活动也可能重叠。CPU 与设备时间不能相加作为推理总时间。

接口和支持活动的依据见 [PyTorch Profiler 文档](https://docs.pytorch.org/docs/stable/profiler.html)；服务器厂商 HIP 构建的实际支持仍需上述三组实测，不能从上游文档推定。

### 本地检查

```bash
python tools/check_profile_inference.py
python tools/profile_inference.py --help
```

依赖无关的编排测试使用模拟 profiler，验证短窗口、完整参考、阶段持久化、异常传播、Hooks 清理、CPU-only 空设备列、旧属性兼容和 CPU 事件排除。它不能证明真实 DCU Kernel 采集成功；服务器应至少完成上面一组短窗口并检查 CSV 内容，再运行三组对照及原始 Benchmark 回归。
