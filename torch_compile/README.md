# ProGen2 FP32 Torch Compile 独立实验

## 目的与边界

从 `origin/main` 的 `51055ddecae7aed7d309281060088fad575e0377` 创建独立 Worktree / `feat/torch-compile`，不包含 `feat/attention-core` 的实现或提交。
本实验只改变 Compile 这一类因素，复用未修改的 `baseline.solution.Solution` 模型加载、FP32 参数、greedy decoding、动态 KV tuple、reset 和 generate 接口。
没有 SDPA 替换、Flash、低精度、量化、KV/RoPE 重写、自定义 HIP Kernel 或整个模型编译。
`baseline/solution.py`、模型源码、`public_test.py`、Benchmark 和 Profiler 均不修改。

本地只做开发和 CPU 探针；没有登录服务器或执行 DCU Benchmark，也没有修改依赖。
初版交付时没有 DCU 性能或完整生成结论；用户后续回传结果见下方缓存修复记录。

## 配置与实际编译范围

| `PROGEN_COMPILE_SCOPE` | 实际范围 | 保留 Eager 的部分 |
| --- | --- | --- |
| `original` | 不调用 Compile，不包装模型计算方法 | 全部原始路径 |
| `compile-gelu` | 每个真实 ProGenMLP 的 `act.forward` | FC、Attention、Block、生成循环等 |
| `compile-mlp`（默认） | 每个真实 ProGenMLP 的原始 `forward`：FC In → 原始 GELU → FC Out → Dropout | Attention、Block 外层与生成循环等 |
| `compile-attention` | 每个真实 ProGenAttention 的原始 `_attn`：QK、scale、原 causal mask、softmax、AV | QKV/输出投影、RoPE、KV cat、merge、生成循环等 |
| `compile-block` | 每个真实 ProGenBlock 的原始 `forward`，包含 LayerNorm、Attention、MLP、残差 | Block 外模型逻辑和 Python greedy 循环 |

只给选定实例绑定编译后的 callable，不替换类、不改变参数、state_dict 或模块路径，不修改全局 RoPE 函数。
RoPE 单独提供 `--scope rope` 能力探针，编译实际 `apply_rotary_pos_emb`；不添加全局函数补丁。
Block 配置自然包含原始 RoPE 和 KV 拼接，但不改变它们的算法和存储方式。

`PROGEN_COMPILE_MODE=default|reduce-overhead`，默认 `default`。
使用 Torch 自带的 Inductor mode adapter 执行实际后端，不把列出后端等同于执行成功。
这是 Torch 的私有 API，目标环境为 2.4.1；缺少 API 或模式不支持时直接失败。
`reduce-overhead` 请求的 CUDA/HIP Graph 优化可能因设备、动态输入或存活的 KV 输出被 Torch 跳过，必须检查日志；仅 callable 可运行不代表 Graph 已生效。
不为了运行该模式而修改 KV 生命周期或自动降级到其他模式。

为严格排除编译器自身的 Attention→SDPA 模式替换，所有 Compile 配置都设置 Inductor `pattern_matcher=False`，并拒绝入口 FX 图中的 SDPA/Flash 算子。
这会同时关闭其他 FX 模式替换，可能减少收益；Inductor 的逐元素调度/融合仍可工作。
该受控配置与任意默认 Inductor 配置的性能不可直接混为一谈。服务器仍应检查实际生成代码/算子，厂商实现不能只凭上游文档推断。

## 动态形状、失败和编译统计

`PROGEN_COMPILE_DYNAMIC=auto|true|false` 分别传入 `dynamic=None|True|False`，默认 `auto`。
不假设 True 更快，不调整 Dynamo 缓存上限，也不预先强制某个维度动态化。
Prefill、Q=1 decode、带缓存 chunk、不同 batch 以及 None/tuple KV 输入都可能产生独立图或 guard 失配。
特别是 Block 包含位置表生成和 KV cat，可能比单独 MLP/Core 更易重新编译。

编译区域使用 `fullgraph=True`。Graph Break、后端异常、不支持环境直接报错；拒绝 `suppress_errors` 或禁用编译的环境。
入口设有 Eager 执行陷阱，防止 Dynamo 跳过目标后仍把 Eager 记录为 Compile。
框架自身的 `RestartAnalysis` 会原样传播给 Dynamo，并单列为 `framework_restart`；本实验不实施重试。
Compiled graph 内继续调用外部 ATen GEMM 等属于正常 Inductor lowering，不等同于整个目标静默退回 Eager。

通过 `PROGEN_COMPILE_REPORT=/绝对路径/report.json` 保存：

- Git Commit、分支、dirty 状态、Torch/HIP、配置、目标路径和磁盘缓存路径。
- `module_cache_policy` 与 `compiler_entrypoints`：区分共享函数入口和逐实例入口；入口数量不等于后端编译或 Kernel 数量。
- 每次后端调用的输入 shape/stride/dtype/device、compile ID、状态、耗时、失败 traceback。
- `backend_invocations` 是后端调用次数，包含初始图、重复编译和框架分析重启，**不是 Kernel 数**；依据 frame compile ordinal 单列 `recompilation_backend_invocations`，无法取得时留 null。
- Dynamo counter delta、版本相关的帧编译指标（可用时含 tracing / backend 时间和失败原因）。原生指标可能有有界历史，不能当无限日志。
- 模式请求和实际 Inductor options；实际 Graph 是否被跳过仍以 stderr 为准。

后端回调耗时 `backend_compile_s` 不含完整 Dynamo tracing，也可能包含磁盘缓存命中开销；不能称为全部冷启动成本。
首次完整调用耗时包含编译和执行，单独记录，不以减去后端耗时的方法构造“稳定推理成绩”。
JSON 的 `backend_compiled_runtime_not_certified` 只表示后端返回了可调用对象，实际过程完成与一致率看 probe / diagnostic / 正式 result 的状态。

## 工具与验收分工

- `tools/probe_torch_compile.py`：实际执行 FP32 Inductor 运算；primitive 不需要权重或 Transformers。其他 scope 使用 AST 提取仓库原模型定义与已安装的真实 GELU，无权重加载；覆盖 B=1/2/1、Q=8/1/1/3、KV 增长、第二次请求缓存复用。`--real-width` 使用 E=1536/H=16/D=96/rotary=48；`--instances 27` 比较 27 个独立 Block 实例，各自维护 KV，不构成串联的完整模型。
- 探针以 FP32 `rtol=2e-5, atol=2e-6` 比较输出；非 Block 配置要求 KV 逐位一致。Block 会改变 QKV/LayerNorm 的归约顺序，KV 与输出使用上述容差，并检查参数不变。**这些不是完整生成验收。**
- `tools/check_torch_compile.py`：配置、实例隔离、参数、无 Compile 对照、禁用环境、后端错误、Eager 陷阱、Graph Break 拒绝、SDPA 拒绝及官方加载接口测试；不把 mock 编译当成真实编译成功。
- `tools/diagnose_torch_compile.py`：使用完整模型和原有四负载，首次请求及两次复用请求分别记录耗时、逐请求新增编译/重编译/Graph Break、原参考 same/total，并给出复用均值。独立诊断，不能替代正式 Benchmark。
- `tools/run_torch_compile_server.sh`：手动运行单个配置，依次做设备探针、完整模型诊断、Baseline 和实验 Benchmark、8 Token CPU+DCU Profile，保存本轮独立目录，任一步错误即停止。
- `tools/summarize_torch_compile.py <本轮目录>`：离线汇总原始正式计时、每轮 same/total、均值及编译信息；不自动寻找其他旧轮次。

正式 Benchmark 每个负载仍 warmup 3、repeat 5，覆盖 B1/L32/G256、B8/L32/G256、B4/L32/G512、B4/L512/G64。
其计时与一致率代码完全不变。正式计时不包装 generate。当前在原计时起点之前读取轻量计数器、在原 elapsed 计算完成后写记录：`warmups` 与 `runs[].compile` 明确区分预热/测量、记录后端事件区间、编译耗时和图中断。生成调用、同步顺序、四负载、warmup/repeat、一致率公式保持不变。
若正式测量阶段仍有 recompiles，其计时仍包含编译，不能宣称已经稳定；保留原始结果并分析日志，不删去异常轮次或从耗时里扣编译。
诊断无新增后端调用也只说明这组输入复用了图，不证明所有输入均不重新编译。

Profile 单独进程，只采集包含 prefill 的 8 Token CPU+DCU 窗口。历史 `8900jE` 使用了默认 module scopes；当前服务器脚本对 original 和实验配置各运行一个 B1→B8 进程，显式 `--no-module-scopes`。原始 Profiler 的默认值不改，实际选项以 metadata 为准。每个负载的 `compile_calls` 分别记录 warmup、可选 unprofiled、profiled 的编译事件；profiled 的完整 sidecar 在停止采集之后保存。
没有模块报表时不运行要求模块归属 CSV 的 accounting checker；保留原 Profiler 的 CSV/JSON，离线摘要只核对本次结果。
需进一步分析归属时先阅读 `docs/PROFILING.md`，单独研究 Hooks 兼容性，不修改原归属算法。

## 本地实际验证（2026-10-28）

macOS CPU，现有 `py311` 环境 Python 3.11 / Torch 2.13.0；未安装、升级或降级依赖。
Torch 版本与服务器 2.4.1 不同，不能证明厂商 Inductor、Triton 或 gfx936 可用。

- Python 编译检查和 shell `bash -n` 通过；控制测试 10 项通过。
- 原有 Profiler / module / hierarchy 模拟测试共 51 项通过。
- 实际 Inductor default/auto，单 Block E=128/H=16/D=8：

| scope | 已比较调用数 | 后端调用数 | 最大绝对误差（输出及 KV） |
| --- | ---: | ---: | ---: |
| compile-gelu | 12 | 5 | 0 |
| compile-mlp | 12 | 5 | 0 |
| compile-attention | 12 | 6 | 2.38418579e-7 |
| compile-block | 12 | 8 | 7.15255737e-7 |
| rope 独立函数 | 4 | 3 | 0 |

上述每个 scope 的最后一组重复输入均无新增后端编译；这不是运行时间排名。
另外用 27 个实际源码 Block 实例做 compile-mlp 单 Token CPU 执行 smoke check，通过且共触发一次后端编译；不代表完整 27 层模型生成验收。
另外，真实宽度的 Attention / dynamic=True 通过 12 次比较，最大误差 2.38418579e-7；后端 7 次调用中有一次 Torch 自身 TensorifyScalarRestartAnalysis、6 次编译返回。
MLP / dynamic=False 通过 12 次比较，后端调用 6 次，最大误差 0。
`reduce-overhead` primitive 在 CPU 通过 3 次比较、后端调用 2 次，误差 0；不证明 HIP Graph 可用。

初始 `fusion` / Torch 2.1.2 primitive 的实际编译失败：缺少 `pkg_resources`。该环境也没有 Transformers，因此不能执行需要真实 GELU 的夹具；没有安装修复或 Eager 降级。
未运行本地全模型权重加载、完整生成一致率、DCU Benchmark 或真实设备 Profile。

## 逐层绑定方法缓存修复（2026-10-28）

用户回传的 `bc17a49` 服务器日志表明：primitive 与单 Block GELU 探针成功执行了 Inductor，
但完整模型的 GELU 路径因 `___check_obj_id(L['fn'], ...)` 连续重编译，触及默认缓存上限 8。
当时只有 original 完成正式 Benchmark 和 Profile，Compile 配置没有端到端成绩。

原因是所有 `strict_entry` 共享 code object，却各自捕获不同层的绑定方法对象。
初次修复按原始 unbound function 在 Session 内复用编译入口，再将 compiled callable 绑定到各模块，
使模块成为显式参数，闭包不再捕获逐层绑定方法。不同 Session 不共享编译入口。
不提高缓存上限，保留 fullgraph、异常传播及 Eager 陷阱。

修复后，本地现有 Torch 2.13.0 CPU 环境控制测试 11 项通过；四个配置分别使用
27 个独立实例，完成 324 次输出/KV 比较。后端调用总数为 GELU 5、MLP 5、Attention 6、Block 8，
没有随 27 个实例逐层增加。最大误差分别为 0、0、2.38418579e-7、9.53674316e-7。
另有结构回归检查保证编译入口只捕获未绑定函数，避免依赖新版 Dynamo 自动泛化绑定方法而漏检。

服务器脚本已将模块探针升级为真实宽度的 27 实例检查（两套参数需要额外设备内存），
通过后再加载完整模型。修复仍需用户在海光 Torch 2.4.1 上复测；CPU 测试不证明服务器已恢复或获得提速。

## MLP 子模块身份 guard 修复（2026-10-29）

用户回传的 `3db0f99` 结果中，`compile-gelu` 已完成四负载 Benchmark，生成一致率均为 100%。
同轮耗时相对 Baseline 分别增加 2.46%、4.47%、2.06%，第四负载降低 2.05%，没有全面提速。
`compile-mlp` 的 27 实例探针则在 instance8 失败：guard 为
`___check_obj_id(L['args'][0].act, ...)`。前八个实例均为同一 B1/Q8/K8，
说明此次缓存耗尽来自子模块身份，尚未涉及 KV 增长。

当前策略：GELU 保留已验证的共享 unbound function 入口；MLP、Attention、Block 按模块实例
分别创建入口 code object，使 Torch 2.4 对子模块设置的身份 guard 在各自缓存内工作。
只克隆严格入口的 code object 并赋予唯一名字，入口 bytecode 与原模型方法均不修改。
不关闭 guard、不修改缓存上限、不改计算或模块结构，不静默重试或降级。
不同实例不能再靠共享此入口的 Dynamo 图降低启动成本；Inductor 自身的磁盘缓存仍按原配置处理。
单实例因过多形状变体触及自身缓存上限时仍明确报错。

本地现有 Torch 2.13.0 CPU：控制测试 12 项通过，其中新增显式要求激活对象身份的
Dynamo 前端测试（不是 Inductor 性能测试），确认 27 实例均可执行，重复调用不增加后端次数。
实际 Inductor 数值探针每配置均完成 27 实例、324 次输出/KV 比较：

| scope | 编译入口数 | 后端调用数 | 最大绝对误差 |
| --- | ---: | ---: | ---: |
| compile-gelu | 1 | 5 | 0 |
| compile-mlp | 27 | 135 | 0 |
| compile-attention | 27 | 162 | 2.38418579e-7 |
| compile-block | 27 | 216 | 9.53674316e-7 |

四配置最后一组 B1 重复输入（108 次调用）均无新增编译。后端次数增加是显式记录的启动成本，
不能据此承诺性能收益；海光 Torch 2.4.1 的 27 实例探针、完整生成和正式 Benchmark 仍需重跑。

## 服务器命令

由用户在现有 HIP 环境手动执行。若状态显示与切换/拉取冲突的改动，先停下处理，不 reset、stash 或覆盖。
以下脚本已推送到 `origin/feat/torch-compile`；不需要安装依赖。首次建议逐项从 GELU、MLP 到 Attention、Block。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/torch-compile
git pull --ff-only origin feat/torch-compile
git status
git log -1 --oneline
ls -lh torch_compile/{solution.py,core.py,README.md} \
  tools/{probe_torch_compile.py,check_torch_compile.py,diagnose_torch_compile.py,run_torch_compile_server.sh,summarize_torch_compile.py}
python tools/check_torch_compile.py

# 每条命令独立进程和结果根目录。失败后先检查本轮日志，不继续后续配置。
for scope in original compile-gelu compile-mlp compile-attention compile-block; do
  bash tools/run_torch_compile_server.sh "$scope" default auto || break
done
```

脚本为每轮创建新根目录，保留 `commit.txt`、Git 状态、配置、probe/diagnostic、正式 Benchmark、配对 Profile 和编译 sidecar。
`stages.jsonl` 记录实际执行顺序、命令、退出码及阶段墙钟。
终端显示阶段和测量摘要；全部 warning/guard/重编译详情写入 `<stage>.stderr.log`，普通输出写入 `<stage>.log`。
失败时终端显示 stderr 最后 40 行并停止，不屏蔽失败、不重试。

每次后端回调追加一条 `<stage>-backend.events.jsonl`，含 `call_context` 和事件索引；完整 `<stage>-backend.json`
在调用结束的计时区间之外及正常进程退出时保存，不再逐回调重写整个增长中的报告。异常终止时 JSON 快照可能落后于事件日志，需结合阶段退出状态判断。

汇总输出为 `summary.log`、`summary.json`、`compile-calls.csv`，包含逐次耗时、均值、min/max/CV、同轮 Baseline 对比、实际测量中的新增编译次数及 Hooks 状态。
旧结果没有逐调用计数时明确显示 unavailable，不把缺失当成零。

全流程完成或失败都会尝试生成 `evidence-manifest.json`，保存本轮文件和缓存 `.py`/`.json` 的相对路径、大小、SHA-256，
排除清单自身及二进制缓存。status 是流程退出状态，不代表生成一致率或 accounting 验收通过。
沿用仓库现有 777 输出权限处理；不改用户提供的权限策略。

每次从 `data/torch-compile.<scope>.<mode>.<dynamic>.XXXXXX` 新建根目录；必须保留终端打印的确切路径。
同轮进程共用该根目录内的磁盘缓存，每个 Python 进程的 Dynamo 内存图缓存重新开始；正式 Benchmark 是经过探针/诊断的磁盘缓存条件，不宣称全冷启动。

可选环境变量（默认均为 0）：

```bash
# 显式开启 original / Compile、B1→B8 的短 Trace，用于查看 CPU 提交间隔。
PROGEN_PROFILE_TRACE=1 bash tools/run_torch_compile_server.sh compile-mlp default auto
# 正式四负载按 Baseline→Compile→Compile→Baseline 四个进程运行，额外增加测试时间。
PROGEN_BENCH_ABBA=1 bash tools/run_torch_compile_server.sh compile-mlp default auto
```

这些命令在上方已检查、拉取分支并确认提交的同一服务器 shell 中执行，不安装或修改依赖。
ABBA 每个进程仍 warmup 3、repeat 5；所有测量保留，不扣编译耗时或删除慢轮次。

基础配置通过后，再逐个改因素，以下命令同样先创建新目录、运行模式/设备探针，失败即停止：

```bash
bash tools/run_torch_compile_server.sh compile-mlp default true
bash tools/run_torch_compile_server.sh compile-mlp default false
bash tools/run_torch_compile_server.sh compile-mlp reduce-overhead auto
```

其他 scope 的动态/模式消融按相同方式单独执行，不把所有组合自动展开。
如需单独探测 RoPE，在已确认分支和版本的同一 shell 中：

```bash
rope_run=$(mktemp -d "$PWD/data/torch-compile.rope.XXXXXX")
TORCH_LOGS=graph_breaks,recompiles \
TORCHINDUCTOR_CACHE_DIR="$rope_run/cache/inductor" TRITON_CACHE_DIR="$rope_run/cache/triton" \
  python -u tools/probe_torch_compile.py --device cuda:0 --scope rope --real-width \
  --mode default --dynamic auto --report "$rope_run/probe.json" > "$rope_run/probe.log" 2>&1
cat "$rope_run/probe.log"
```

离线复核用本轮终端打印的确切根目录：

```bash
python tools/summarize_torch_compile.py /root/progen2-contest/data/本轮实际目录
```

## 后续组合方向

先获得本分支独立收益、稳定性和完整生成一致率，再另建组合实验分支比较 original、Compile、SDPA、Compile+SDPA。
本分支不合并 SDPA，不以此前 SDPA 的 100% 一致率或性能收益替代 Compile 验收。

当前 MLP batch 扩展与访存调查、证据索引及 SHA-256 清单见 [INVESTIGATION_MLP_SCALING.md](INVESTIGATION_MLP_SCALING.md)。

## 记录工具本地检查

`tools/check_compile_recording.py` 验证逐调用记录；`tools/check_compile_benchmark.py` 通过真实 Benchmark main 的模拟设备集成测试验证记录在原计时区间外；
`tools/check_compile_stage.py` 验证 stderr 分流和失败退出码；`tools/check_compile_manifest.py` 验证证据哈希与缓存排除规则。
这些是控制流程验证，不代表 DCU 实测。此次没有改变模型、编译范围、精度、归属算法或官方计分规则。

本次记录升级的本地验证（2026-10-29）：控制与集成检查共 85 项通过；其中 Benchmark 集成测试使用模拟设备，确认计数器读取和 sidecar 保存位于原计时区间外。
另在已安装的 Torch 2.13.0 CPU 环境实际执行 Inductor，验证 warmup 编译归属、measured 复用、JSONL 与完整快照一致；MLP 两实例 24 次数值比较通过。
Python/Shell 语法与 diff 检查通过。未运行正式 DCU Benchmark 或硬件计数器，本次不宣称推理提速。
