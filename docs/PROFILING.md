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

Profiler 和 Benchmark 的输出根目录及每次运行目录默认设为 `777`；正常结束或捕获异常退出时，本轮目录内保存的文件和子目录也统一设为 `777`，方便通过服务器其他账号下载。此设置不受 umask 影响，不修改旧运行目录；进程被强制终止时可能来不及调整文件权限。

```bash
python tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5
python tools/benchmark_inference.py --submission submission --warmup 3 --repeat 5
# 可选：只运行指定负载；--load 可重复指定
python tools/benchmark_inference.py --submission baseline --warmup 2 --repeat 3 --load load1_b1_l32_g256
```

`--warmup` 是**每个负载**预热调用次数（允许为 0），`--repeat` 是每个负载正式计时次数（至少 1）。预热使用题目包的预热输入，每次调用独立；正式运行使用固定测试输入，每次独立生成，测量前后同步 DCU，并逐字与 FP32 参考比较。输出逐次时间、相同字母数及一致率，而非生物学准确率。结果保存在 `data/benchmarks/` 的独立目录中，目录带 UTC 时间和分支名，JSON 同时记录完整分支名及提交号；每次成功运行后更新 JSON，若中途失败，保留已完成的记录和异常。运行前须自行准备环境及必要的 `build.sh` 构建，此脚本不自动构建。

这是开发期间的多轮诊断工具，不是比赛规定的一次预热、一次计时的正式记录。正式提交仍用上面的 `run_recorded_test.sh`；不能从多轮中挑选各负载最优值拼成正式成绩。

## Baseline 与静态 KV 的成组对照

### KV 与 RoPE 组合实验（`exp/kv-rope`，不含 SDPA）

本分支从 `feat/kv-cache-opt` 创建，真实 merge `feat/rope-cache-opt`，不包含
`feat/attention-core` / `exp/rope-sdpa`。`kv_rope/solution.py` 继承静态 KV 入口，
在初始化后通过原 RoPE 分支的 `install_rope_cache` 绑定表查询。复用输入无关 sin/cos 表，
仍保持 FP32、原旋转公式、QKV 布局及 KV 写入；不能宣称消除了 repeat_interleave、
stack 或 QKV reshape 的拷贝。

`--include-rope` 将对照扩为 baseline、kv_static、rope_cache、kv_rope 四版，
第二轮反转顺序，并分别采集四版 Profiler 和离线守恒检查。摘要同时报告组合版相对
RoPE 单版和 KV 单版的增量加速比，防止把 RoPE 本身的收益误计为 KV 收益。
所有原始结果、版本变化检测和一致率规则保留；SDPA 应作为后续独立组合实验。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/kv-rope
git pull --ff-only origin exp/kv-rope
ls -lh kv_rope/solution.py rope_cache/core.py tools/check_kv_rope.py tools/validate_kv_cache.py tools/check_profile_accounting.py
python tools/check_rope_cache.py --device cuda:0
python tools/check_kv_static.py --device cuda:0
python tools/check_kv_rope.py --device cuda:0
python -u tools/validate_kv_cache.py --include-rope
# 上述入口自动对本轮四个 Profile 目录分别执行离线守恒检查
```

默认四版各两轮、各负载预热 3 次测量 5 次，比原两版测试大约多一倍 Benchmark 时间。
`--include-rope --profile-only` 只采集四版的新短窗口，不重跑 Benchmark。
本地 `check_kv_rope.py` 使用实际组合入口和小规模 Attention 适配器验证组合绑定、
连续请求及 reset、KV 逐位一致和预热后没有频率表生成/新缓存分配。
它不加载完整模型权重，不代替真实 HIP 的完整生成一致率和性能回归。

### 原两版 KV 对照

#### 实际 KV 布局探针（`exp/kv-rope`）

`tools/probe_kv_layout.py --submission rope_cache|kv_rope --load <load-id> --trace`
在同一 RoPE 设置下比较动态与静态 KV。每个进程执行一次完整负载预热，再执行一次完整
正式输入生成，严格核对完整字符参考，在第一层 Attention 捕获 Decode 初期、中期、末期
的实际 Q/K/V 和 Attention weights。保留原对象/stride；之后不再生成新请求，避免覆盖样本。
使用完整 G 确保静态缓存容量与 Benchmark 一致，不用 8 Token 生成的小容量代替。

对每个样本分别测原布局与紧凑布局的 QK/AV、打包 K/V，以及包含打包的两次 MatMul，
记录完整 shape/stride/连续性、缓冲区容量、原/紧凑输出最大差值、逐次同步墙钟及设备
Event 跨度。两次 MatMul 使用捕获的权重，不包含重新计算 Softmax，不是完整 Attention。
紧凑布局可能改变浮点执行顺序；差值原样报告，不作为整个模型的精度验收。
Event 跨度包含主机提交间隙，不能解释为纯 Kernel 时长；同步墙钟也包含计时/同步成本。
应结合每个样本的 `*.ops.csv`、排除已知范围标注的 `*.device.csv` 和短 Trace 看实际设备活动。
Trace 只采集独立算子探针，不采集整段完整生成，因此不会导出完整负载的大 Trace。

该探针不更改生产算子，也不输出比赛成绩。`check_probe_kv_layout.py` 只做本地 CPU
值/stride/打包行为检查；实际 HIP 路径和计时必须在服务器运行。

`python -u tools/validate_kv_cache.py` 在 `data/kv-validation/` 下创建一个独立目录，
默认运行两轮全部 Benchmark 负载：第一轮 baseline → `submission/kv_static`，
第二轮 `submission/kv_static` → baseline（ABBA）。每个作品均使用独立进程，
每轮每个负载预热 3 次、测量 5 次，随后分别采集两版的相同 Profiler 窗口。
默认采集 `load1_b1_l32_g256` 的前 8 Token、CPU+DCU、模块及层级报表，展开第一层
Attention；不默认导出 Trace，也不额外运行未采集对照。两版均使用原始
`profile_inference.py`，保持相同 Hooks 和采集配置。

每版 Profile 完成后，自动对**本轮确切目录**运行 `check_profile_accounting.py`。
阶段失败立即停止，保留 `manifest.json`、逐阶段日志及原始结果，不自动重试或寻找旧数据。
入口记录起始提交、分支及受跟踪改动的指纹，在每个阶段前后核对，并验证子进程记录的
提交/分支一致。检测到切分支、更新提交或修改受跟踪代码时立即失败，不将异版结果合并。
这项检查不会锁住 Git，也不能检测两次检查之间发生后又恢复的修改。运行期间应保持此
checkout 不变，并避免其他实验同时占用同一 DCU。
两版 Benchmark 完成后即生成 `comparison.json` / `comparison.txt`，列出各完整负载中位耗时、
baseline/kv_static 加速比、耗时变化和全部测量的一致性。摘要同时列出逐轮结果和
全部原始测量合并后的中位数，不将两轮中位数再取平均，也不挑选最优值；这不是正式比赛成绩。
Accounting 通过只代表已捕获数据守恒，仍须查看归属覆盖率和 partial 状态。
静态 KV 没有独立 append 标注，此入口保留真实 ATen 名称，不将全部 cat/copy_ 解释为 KV。

服务器执行：

```bash
cd /root/progen2-contest
git status
git branch --show-current
# 预期 feat/kv-cache-opt；若不是，先确认工作区干净，再切换该分支
git pull --ff-only origin feat/kv-cache-opt
ls -lh tools/validate_kv_cache.py tools/check_kv_static.py submission/kv_static/solution.py tools/profile_inference.py tools/check_profile_accounting.py
python tools/check_kv_static.py --device cuda:0
python -u tools/validate_kv_cache.py
# 上述入口已自动执行两版的离线守恒检查，分别保存在 profile-*-accounting.log
# 如需复查，用本轮 manifest.json 中 profile 步骤的 result 所在目录：
# python tools/check_profile_accounting.py /本轮实际Profile目录
```

通过 `--profile-load`、`--profile-tokens` 可对两版同时更改窗口；完整 Trace 需显式加
`--trace`。`--rounds 1` 可显式只跑一轮；默认两轮用于检查运行顺序影响。
Benchmark 始终使用完整四个负载。回传终端打印的整个本轮目录，
其中包含两版 Benchmark、两版 Profile、离线检查日志和对照摘要。

若 Benchmark 已完成而 Profiler 中途失败，可在确认当前分支和代码后运行：

```bash
python -u tools/validate_kv_cache.py --profile-only
```

该选项在一个新的独立目录中只运行两版匹配的 Profiler 和离线守恒检查，不查找旧结果、
不重跑 Benchmark，也不生成新的性能对照摘要。回传该次打印的完整目录。

本地编排检查：`python tools/check_validate_kv_cache.py`。它使用模拟输出验证双方均运行、
目录绑定、中位数和失败传播，不是实际硬件测试。

静态 KV 使用可复用的 `[B,H,capacity,D]` 存储，通过缓存的 stride 和序列偏移创建
写入/有效历史视图，避免对所有维度逐一切片。视图对象按 `(offset, length)` 缓存，
同一缓冲区上的重复请求复用这些对象，避免每步再次调用 `as_strided`；每次写入仍使用
本请求新计算的 K/V。重新分配存储时清除旧视图，不能沿用旧存储的别名。
缓存视图不代表已有有效历史，不能代替本请求显式传入的 past。
只在 Prefill 检查 batch、容量、dtype
和设备是否要求新分配；请求内不自动扩容。新请求从 `past_key_values=None` 开始，
只读取本请求已覆盖的有效前缀，`reset()` 使缓存失效但保留存储。单 Token 请求关闭
无后续用途的缓存写入。多 Token 的 Prefill 仍写入缓存供 Decode 使用，不能声称已消除这次写入。

`python tools/check_kv_static.py` 直接加载仓库 Attention 和 Solution 类定义，
使用 Torch 小规模张量检查 FP32 输出/KV 与原动态实现逐位一致、连续请求、旧数据污染、
重置、batch/容量变化、dtype 变化、上下文边界和预热后的分配/算子计数。
它不加载完整模型和权重，不替代服务器完整 Benchmark 一致率或真实 DCU 性能验收。

## 算子级 profiler

终端和每个负载的 `metadata.json` 现在单列 `kernel_launch_api_count` 与
`kernel_launch_api_counts`，统计已有 `key_averages()` 中 CPU 侧已识别的 Kernel launch
API 调用次数，例如 `hipLaunchKernel`、`hipExtModuleLaunchKernel`。原始算子 CSV
原本已保留各 API 的 `calls`，新增的是总数、分 API 明细及终端展示。
不增加推理、原始事件扫描、`key_averages()` 调用或强制 Trace 导出。

这是捕获到的主机 API 调用数，不保证 launch 成功，也不等于设备 Kernel 活动数。
Graph launch 单独记录为 `graph_launch_api_count(s)`，不能按一次 graph launch 算一个
Kernel。只按代码中的确切 API 白名单统计，其他 API 不猜测；未观察到任何受支持调用时
标记 `launch_api_status=not_observed`，不解释为实际执行了零个 Kernel。
CPU-only 可统计捕获到的主机调用，但不能据此声称设备 Kernel 已采集。
原有 `device_activity_count` 包含拷贝等设备活动，也不能当成 Kernel 数。
实际设备 Kernel 数需从显式导出的 Trace `cat=kernel` 等可靠活动类别核对，
不能按 CUDA/HIP 设备类型或名称猜测。新增统计不改变设备归属或原有 CSV 字段。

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

### 模块 Total / Self 报表

服务器小模型探针（Torch 2.4.1 / HIP 6.1.25065）的实测结果中，10 个带关联的设备活动均能通过唯一 CPU event ID 找到模块。16 个原始设备事件还包含 `module::…` 的设备侧标注范围，因此不能把全部 CUDA/HIP 事件视为 Kernel。本实现排除与已安装模块标注及 `contest_generate` 完全同名的设备范围；该名称核对仅用于排除已知标注，不用于推测 Kernel 归属。其他无法解释的关联仍按缺失处理。该探针验证了关联路径，尚不能证明 ProGen2 的所有事件都能关联。

将更新的 `tools/profile_inference.py`、`tools/module_report.py`、`tools/probe_profiler_links.py` 同步到服务器后，先用同一个小模型验证报表：

```bash
python -u tools/probe_profiler_links.py --device cuda:0 --report-dir /tmp/progen2-module-probe
```

此目录输出 `probe.modules.csv` 和 `probe.module_ops.csv`。随后运行 ProGen2 的 8 Token 诊断窗口：

```bash
python -u tools/profile_inference.py \
  --submission baseline \
  --load load1_b1_l32_g256 \
  --profile-tokens 8 \
  --activities cpu+cuda \
  --module-scopes --module-report --module-sort dcu_self --module-top 30

# CPU-only 采集：模型仍在 DCU 执行，模块 DCU 字段为空
python -u tools/profile_inference.py \
  --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 \
  --activities cpu --module-scopes --module-report --module-sort cpu_self
```

`--module-report` 为可选功能，要求启用模块 Hooks；不会改变未指定它时的生成长度或旧命令默认值。`--module-sort` 支持 `dcu_self`（默认）、`dcu_total`、`cpu_self`、`cpu_total`、`calls`。设备指标不可用时默认排序回退为 CPU Self，并明确提示；`--module-top` 只限制终端类别表格行数，不截断 CSV 或树文件。终端默认按真实模块类型汇总，不逐层平铺。短窗口仍是含 prefill 的诊断调用，不能与完整 Benchmark 直接比较。

新增产物：

- `<load>.modules.csv`：实际执行的模块路径、类型、调用次数、CPU/DCU Total/Self 微秒及百分比、归属状态。
- `<load>.module_ops.csv`：通过 CPU 事件父链找到最具体模块后，按该模块和 CPU Function 事件名称分组的统计。包括算子与 CPU runtime Function 事件，不包括模块范围或其他用户范围。父模块不会重复列出子模块内部的算子。
- `metadata.json` 中每个 load 的 `module_report`：算法和分母定义、CPU 树及原始 Kineto 可用性、模块调用数量、设备归属状态与覆盖计数、实际排序字段。`phase_times_s.module_report` 单列新增报表开销。

原始算子 CSV、`device.csv`、原有 JSON 字段和可选 Trace 均保留。`device.csv` 的字段不变，但修正了已知 GPU 标注范围被混入设备活动的问题，并新增元数据计数 `device_annotation_count_excluded`；不能将修正前后的设备活动数直接解释为 Kernel 数量变化。模块报表不使用原始算子聚合中的设备 Total/Self 字段。

**CPU 定义**：每次同步模块调用的 CPU `record_function` 区间长度为 Total；Self 为该区间长度减去原生 `cpu_parent` 树中直接子模块区间的并集长度。中间可以有非模块 CPU 事件。对同一路径多次调用逐次累计，子区间重叠只减一次。这是累计的 **CPU 模块作用域墙钟时间**，包含 Python 和等待开销，不是 CPU 忙碌时间，也不是 `aten` 算子时间和。异步 CPU 范围不参与计算。若原生父链不可用，只保留模块 Total，Self 与百分比留空。

`module_ops.csv` 的 CPU Total 是归属于该最具体模块的每个同步 Function 事件区间长度之和；CPU Self 扣除该 Function 的直接 CPU 子事件区间并集，口径与模块 Self 不同。Function Total 可能嵌套重叠，不能相加当作模块 Total，Function Self 的和也不包含模块范围内未标注的 Python 时间。

**DCU 归属**：读取已采集的原始 `kineto_results.events()`，通过设备活动的 `linked_correlation_id()` 找到唯一的同步 CPU `FunctionEvent.id`，再沿原生 `cpu_parent` 找到最具体模块。此路径与 [PyTorch 2.4.1 原生关联实现](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/autograd/profiler.py) 使用的 ID 关系一致，并已由上述服务器小模型探针验证。模块 DCU Self 只累加归属于该模块的设备活动；Total 包括后代模块的归属。一个设备活动仅计入一个模块 Self，每个祖先模块路径的 Total 计入一次。递归重复路径的设备 Total 按路径去重，CPU Total 仍逐调用累计。

设备记录使用 correlation、linked correlation、设备、stream/resource、开始时间、持续时间及名称的完整身份去重，不以 correlation ID 单独去重。这里使用时间字段仅用于识别重复记录，**不以时间包含关系判断异步设备归属**。设备活动可能包括拷贝；设备时长是累计活动 Duration，存在并行重叠时不代表 DCU 墙钟时间。`module_ops.csv` 的 DCU Self 为直接关联到该 Function 的活动，Total 可包含同一最具体模块内部的子 Function 活动；同一分组的 Total 对活动去重，嵌套 Function 的 Total 仍不可跨行求和。仅关联到模块范围、没有 Function 关联的设备活动可以计入模块，但不会虚构一行内部算子。

**完整性与留空**：`dcu_status=correlated` 表示已捕获、排除已知标注后的设备活动均有唯一 CPU 关联；并不证明采集器没有丢失活动。关联到模型范围外 CPU 事件的活动单独计数，不分配给模块。存在无法关联的活动时标为 `partial`，已有归属值仅表示可确认的部分，没有可确认活动的模块 DCU 字段留空；完全没有可确认模块归属时为 `unavailable`。CPU-only 为 `not_requested`，所有 DCU 字段留空。模块 CSV 的 `attribution_status` 同时注明 CPU 树和 DCU 状态；部分归属不是完整热点结论。

**百分比分母**：两个 CPU 百分比均使用按线程/node 分组的最外层模块区间并集长度，再跨线程/node 求和；这不是全部模块 Total 的和。两个 DCU 百分比均使用去重后、排除已知标注的全部设备活动 Duration 之和（含模型范围外活动），不是所有模块 Total 的和。`partial` / `unavailable` / CPU-only 的 DCU 百分比全部留空。嵌套模块 Total 的百分比跨行求和可以超过 100%；并发/递归调用的 CPU Total 也可能相对区间并集超过 100%。实际分母数值保存在 `module_report` 元数据中。

**实际 ProGen2 结构边界**：仓库模型的 Block 为 `transformer.h.<i>`（`ProGenBlock`），下有 `ln_1`、`attn`、`mlp`；Attention 内有 `qkv_proj`、`out_proj`，MLP 内有 `fc_in`、`fc_out`，最终 LayerNorm 是 `transformer.ln_f`。运行时以 `solution.model.named_modules()` 的真实名称和类型建立标注目录，不硬编码这些路径。RoPE 是 `apply_rotary_pos_emb` 函数，KV 拼接是 Attention forward 中的 `torch.cat`，没有各自独立的 `nn.Module`。它们的真实事件可归属 Attention Self，但当前范围不能可靠区分某次 `aten::cat` 属于 RoPE 还是 KV Cache，因此不生成猜测性的 RoPE/KV 子模块行。共享模块使用 `named_modules()` 给出的规范路径；没有执行 forward 的容器也不会凭结构补行。

事件树复用 `prof.events()` 已缓存的解析结果，只执行一次原有 `key_averages()`。模块归属缓存最近模块，按已存在的父链处理，不重新构造整棵时间嵌套树，不自动导出 Trace。只有指定 `--module-report` 才读取原始 Kineto 事件并计算新增报表。

本地检查：

```bash
python tools/check_profile_inference.py
python tools/check_module_report.py
```

这些测试使用明确标识的模拟事件，验证嵌套与重复调用、区间并集、原生父链归属、设备唯一 Self、重复记录、GPU 标注排除、CPU-only 留空、缺失/歧义关联、分母、Hooks 清理及原有输出兼容。真实 ProGen2 的归属覆盖、8 Token 报表、报表额外开销以及原始 Benchmark 回归仍需服务器运行确认。


### 分层热点总览和具体层展开

启用 `--module-report` 后，终端首先显示全模型模块类别（真实 `module_type`，例如 `ProGenAttention`、`ProGenMLP`、`Linear`、`LayerNorm`）的 CPU/DCU Total、Self、调用次数与每次调用平均值。27 个 Attention 层合成一类，不再占据 27 行。类别 Total 仍是包含后代的统计，各类别之间不能相加作为全模型耗时；类别 Self 按最具体模块类型分区。

每个负载额外保存：

- `*.summary.txt`：所有模块类别的总览、调用均值、关联覆盖率和守恒检查。
- `*.tree.txt`：跨层合并的模块 → 子模块 → 原生 CPU Function / ATen 事件树。数字模块位置按 `[*]` 合并，相同父分组下只合并相同模块类型和局部角色。例如所有 Block 的 `attn.qkv_proj [Linear]` 合并，`out_proj [Linear]` 保持另一分支。父子关系均来自实际事件父链，没有执行的模型容器不补行。
- `*.hierarchy.csv`：`view`、`node_id`、`parent_id`、`kind`、名称、类型、包含的模块路径、调用数、四种时长和四种调用均值、归属状态。通过 `parent_id` 恢复结构；完整设备活动名默认只写在此 CSV 的 `kind=kernel` 行。设备活动可能包括拷贝，不能仅凭这个节点类型把所有活动解释成计算 Kernel。

合并类别/树节点的 CPU Total 使用同一线程/node 内的区间并集，再跨线程/node 累加；每次调用均值是显示值除以调用数。类别 DCU Total 对一次活动经过的同一模块类型只记一次，避免递归同类型模块重复统计。模块树 Total 按原生祖先模块归属累计；Function Total 按同一模块内的原生祖先 Function 累计。Module Self 扣除子模块，Function Self 扣除直接 CPU 子事件，两种 Self 定义不同，不能把模块行和其算子行的 Self 一起求和。原有 `modules.csv` / `module_ops.csv` 的字段和逐调用统计口径保留。

单次采集同时生成跨层合并树和某一具体层的详细子树：

```bash
python -u tools/profile_inference.py \
  --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 \
  --activities cpu+cuda --module-scopes --module-report \
  --module-expand transformer.h.0.attn --module-top 12
```

详细子树追加在 `tree.txt` 的 Detail 部分，CSV 中对应 `view=detail`。它按实际模块调用祖先筛选，不按字符串前缀猜测归属。若没有实际执行的对应模块，会明确显示未匹配。**`grouped` 和 `detail` 是同一批活动的两种视图，不能把两种视图相加。** 添加 `--module-kernels` 可在树文件中显示完整设备名称，仍不在终端类别榜中打印长名称。查看已经保存的 Kernel 对应关系无需再次采集，可在 `hierarchy.csv` 中沿其 `parent_id` 找到直接关联的 Function。

Attention 下的 `aten::bmm`、`aten::softmax`、`aten::cat`、`aten::copy_`、`aten::mul` 等按真实 Function 事件显示。没有独立范围时不会把 `mul/add` 命名为 RoPE，也不会把 `cat/copy` 命名为 KV Cache；两次 `bmm` 无可验证的区别时保留同一算子名。非 ATen Function 显示为 `Other: <真实名称>`。无法关联 CPU 的设备活动放入顶层 `Unattributed/Other`，与已关联到模型外 CPU 操作的活动分别统计；仅关联到模块、没有 Function 关联的活动放在模块下的 `Unattributed/Other (no Function link)`。

`DCU attribution=partial` 时，终端和文件显式显示唯一 CPU 关联覆盖率、模块归属覆盖率（事件数和时长）、missing / ambiguous / missing-fields / outside-module 数量。带 `*` 的设备值只代表已确认的部分时长；`n/a` 或 CSV 空字段表示不可用。缺少活动身份字段时无法可靠去重，覆盖率留空，单列未知原始记录数，不虚构 Kernel 行。覆盖率分母仅限已捕获的活动，不能证明采集器没有丢事件；模型外关联也不能冒充模型内部耗时。

新增层级信息复用当前事件树、最近模块缓存和原始 correlation 扫描；不会增加一次模型调用，也不会再调用 `key_averages()` 或导出 Trace。模块类别和树节点只保存聚合结果及计算 CPU 区间并集所需的数据。所有报表开销仍计入 `phase_times_s.module_report`。

### 服务器 8 Token 验收与离线检查

将修改的 `profile_inference.py`、`module_report.py` 以及新增的 `hierarchy_report.py`、`check_profile_accounting.py` 同步到服务器 `tools/`，执行上面的 8 Token 命令。记下终端打印的本轮 **确切输出目录**，随后执行（替换下面的路径）：

```bash
python tools/check_profile_accounting.py /本轮实际输出目录
```

该检查只读取已保存的 JSON/CSV，不导入 Torch、不运行推理。它核对：

- 唯一活动数 = 模块归属 + 模型外关联 + 缺失关联 + 歧义关联。
- 合并视图中的 Kernel 活动次数、Duration 与已识别的去重设备活动一致。
- 原始模块 Self、分层模块 Self、类别 Self 均对应已归属模块的唯一活动时长。
- 原始算子 Self 与直接 Function 关联时长一致，且不超过模块 Self；差额是仅能归属模块的活动。
- 保存的模块、算子、设备和层级 CSV 与元数据数值一致。原始 `device.csv` 保留记录数量，和分层去重后的数量比较时明确加回重复记录及身份字段缺失记录。

`passed=true` 表示这些保存结果及计数关系通过检查，不表示 `partial` 已变成完整归属；同时检查 `dcu_attribution` 和 `coverage`。设备计数与原始设备 CSV 不一致时会显示失败，需要检查原始事件解析差异，不能用人为补数消除差异。CPU+DCU 没有有效设备统计或无法识别活动身份时不会通过设备验收。

请保存并回传本轮终端输出、`metadata.json`、`summary.txt`、`tree.txt` 及离线检查输出。原始 Benchmark 逻辑未改；需要重新确认完整负载性能与一致率时仍单独运行原来的 `--warmup 3 --repeat 5` 命令。

新增本地测试：

```bash
python tools/check_hierarchy_report.py
```

测试使用明确标识的模拟事件，覆盖 27 层合并、原生 ATen 嵌套、完整 Kernel 关联、指定层展开、递归类型去重、CPU-only、部分/缺失归属、模型外活动，以及保存结果被错误修改时的检测。模拟数据和本地处理耗时不能作为真实 DCU 验收结果。

### 终端两层视图与 Direct ATen Self

终端与 `summary.txt` 的模块汇总拆成两张 80 列窄表：Total/Self 总量表和每次调用均值表，各自重复明确的列标题，避免将八个数值挤到同一行自动折行。过长的类别/算子显示名称以 `~` 缩写，原始名称仍保留在 CSV。

第二层在终端展开当前类别榜中实际有直接算子或子模块的类别（包括 Attention、Linear、GELU、LayerNorm、Embedding 等）；`summary.txt` 保留全部模块类别的直接算子表。指定 `--module-expand transformer.h.0.attn` 时，终端和摘要还会给出这个确切路径自身的算子 Self 表。算子列表优先按 DCU Self 排序，没有设备时长时按 CPU Self 排序。

这层展示仅对已有 `module_ops` 按实际所属模块类型合并，并只累加 `cpu_self_us` / `dcu_self_us`。QKV、输出投影、GELU 等若作为独立子模块执行，其算子不会混入 Attention/MLP 自身的 Direct 列表。嵌套 `aten::linear -> aten::mm` 的 Total 也不会相加作为 Self。`Other` 只合并这些直接归属行里的非 ATen CPU Function；未能关联模块的设备活动继续留在全局 Unattributed/Other，不能猜测属于某类模块。

模块 CPU Self 包含作用域中的 Python/等待等未标注时间，Direct Function 的 CPU Self 和不必等于模块 CPU Self；仅关联到模块而没有 Function 关联的设备时间也不会伪装为 ATen 时间。RoPE/KV 语义仍需独立证据，当前直接保留真实的 `aten::cat/bmm/mul/copy_` 等名称。此次修改不改变事件采集、correlation、原有 CSV 或调用次数。

### 排查 ambiguous CPU correlation

当 `ambiguous_cpu_links` 非零时，使用独立的 `tools/diagnose_profiler_links.py` 入口，参数沿用现有 Profiler，显式启用 `--module-report`。它复用本次采集的事件，额外保存每条歧义设备活动及对应 CPU 候选；不修改正常入口、不更改归属规则，也不额外执行一次采集或导出 Trace。诊断自身的处理时间会计入本轮 `module_report` 阶段。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin main
ls -lh tools/diagnose_profiler_links.py
python -u tools/diagnose_profiler_links.py \
  --submission baseline --load load1_b1_l32_g256 --profile-tokens 8 \
  --activities cpu+cuda --module-scopes --module-report --module-top 12
```

本轮目录新增 `*.ambiguous_devices.csv`（歧义活动的完整名称、设备、时间和 correlation）、`*.ambiguous_cpu.csv`（同 ID 的各个 CPU 候选、scope、线程、父事件、模块及挂载 Kernel 数）、`*.ambiguous_raw_cpu.csv`（原始 CPU 记录的 linked ID 等字段）、`*.link_diagnostic.json`（数量、时长及候选组合汇总）。`matches_report_count` 用于核对诊断枚举数与报表筛选前的 `cpu_id_collision_events`；`namespace_resolved_device_events` 与 `remaining_ambiguous_device_events` 区分已消歧和仍未解决的活动。CSV 仅用于解释碰撞；时间字段不用于猜测 Kernel 归属。检查候选的 ID 语义与原生关联方式后，再决定是否需要修改关联算法。


### 前端/runtime correlation ID 区分与实际子模块组成

用户服务器回传的 CPU 候选样本表明，同一个 ID 可同时表示 ATen 前端事件（原始 `linked_correlation_id=0`）与 HIP runtime 事件（linked ID 指向另一前端事件）。例如 ID 397 的 `aten::mul` 属于 `mlp.act`，而同 ID 的 `hipLaunchKernel` 属于 Attention，不能混成一个查找域，也不能凭名称、时间或模块挑选候选。

有完整原始 CPU 元数据时，报表先按 [PyTorch 2.4.1 原生关联规则](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/autograd/profiler.py) 保留 linked ID 为零的前端记录，再通过 CPU ID、线程与 CPU 名称的精确组合找到解析后的 CPU 事件。这里的名称仅用于联接两个 CPU 记录，不用于推测 Kernel 的功能或模块。GPU 仍通过显式 linked ID 连接前端 CPU 事件。若筛选后仍有多个候选，则继续标为 ambiguous；没有匹配候选则为 missing，不强行恢复。没有完整原始 CPU 字段时维持原来的唯一 ID 保守查找，并在 `cpu_link_policy` 明示策略。

`cpu_link_policy=kineto_frontend_linked_id_zero` 表示启用了原生前端 ID 域筛选。终端和元数据单列原始 ID 碰撞活动数、由域筛选解决的数量；是否能恢复该服务器全部 971 条活动必须由下一轮实测确认。诊断入口的 ambiguous CSV 仍保存筛选前碰撞证据，原文件名保持兼容。CPU 统计、采集配置、原始算子及设备 CSV 不变，模块/算子 DCU 归属可因正确消歧而增加。

终端和摘要还会在每个类别下显示由原生模块父链确定的直接子模块表。Attention 下分别列实际 `qkv_proj`、`out_proj`；MLP 下分别列 `fc_in`、`act`、`fc_out` 等存在且执行过的模块。子模块表展示包含后代的 Total/Self，下面的 Direct 算子表仍仅显示父模块自身的事件，二者不相加。GELU、LayerNorm、Embedding 等的直接算子自动单独展开，不再只展开 Attention/MLP。指定层的详细部分同样显示该层自己的子模块，避免用跨层合计冒充单层统计。

### 完整模块角色与内部 Self 展示

终端在 `--module-top` 指定的类别范围内为每个类别生成详细说明，包括没有直接 Function 事件的叶模块。具有相同类型但不同实际上下文的模块（例如 Linear）会分别按原生模块树中的角色展开：QKV 投影、输出投影、MLP 的 FC In/Out、LM Head 等只在实际执行过对应模块时出现。每个角色分别展示 CPU/DCU Total/Self 和其直接算子的 CPU/DCU Self；MLP 同时展示真实子模块 `fc_in/act/fc_out` 等的 Self，父模块 Direct 不混入这些子模块的算子。

角色级算子汇总直接使用当前分层事件树中最近的模块节点，不再通过模块路径字符串切分已有总量。因此即使不同角色都调用 `aten::mm`，也分别保留其真实归属。全模型类别表和角色表是同一批事件的不同视图，不能再次相加；类别/角色内部的 Direct 只使用算子 Self，不能累加嵌套算子的 Total。只有模块关联而没有 Function 关联的设备时长会单列说明，不伪造 ATen 行。

验证时检查新的 `CPU link policy`、`ID collision activities` 与 `namespace-resolved` 行，然后运行原离线守恒检查。当前采集和前端 ID 关联改进不测量 TTFT/TPS；此类正常推理指标应由独立、无 Profiler 的可观测测试测量，保留比赛 Benchmark 的既有逻辑。
