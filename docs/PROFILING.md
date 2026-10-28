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

在与测试相同的 DCU/PyTorch HIP 环境运行。若作品需要 `build.sh`，先在计时外构建，或先执行一次上面的作品测试。每个负载以测试器相同的不同输入预热一次，再对完整正式输入运行一次分析；模型加载不计入。生成调用前后显式同步 DCU，保存的 `profiled_wall_time_s` 是带 profiler 的同步墙钟时间，包含 profiler 开销，不能作为比赛成绩或与无 profiler 测试的速度直接比较。

```bash
python tools/profile_inference.py --submission baseline
python tools/profile_inference.py --submission submission
# 只分析某个负载；--load 可以重复指定
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256
# 额外导出完整 Chrome trace，文件可能非常大
python tools/profile_inference.py --submission baseline --load load1_b1_l32_g256 --trace
```

输出位于 `data/profiles/` 下带 UTC 时间和分支名的独立目录。每个负载的 CSV 包含全部 PyTorch profiler 聚合事件，列出调用次数、CPU 和设备侧的 self/total 时间（微秒）及百分比；`metadata.json` 包含环境、代码版本、同步墙钟时间和参考结果一致率。可用 Chrome 的 `chrome://tracing` 或兼容的 trace 查看器打开可选 trace。分析整个生成过程可能占用大量内存和时间，必要时按负载分开执行。

默认给 `solution.model` 中的 PyTorch 模块 forward 添加 `module::<完整路径> [类名]` 范围。例如 `module::transformer.h.0.attn [ProGenAttention]` 是第 0 层 attention；其下的线性层也有自己的完整路径和 self/total 数据，普通 PyTorch 算子行继续保留。名称以实际模型为准，可在 CSV 中搜索 `attn`。`--trace` 可以查看运行时嵌套关系；CSV 按名称汇总全部 prefill 和 decode 调用。模块标记只作用于通过 `nn.Module.__call__` 执行、并暴露为 `solution.model` 的模块；自定义实现没有这个属性或绕过模块调用时不会自动标注，程序会在模型不可识别时警告。需要时可在自定义代码里用 `torch.profiler.record_function` 显式标记范围。`--no-module-scopes` 可关闭模块标记以减少开销。

模块 self CPU 时间扣除 profiler 捕获的子事件，total CPU 时间包含子事件。设备侧的父子归属依赖该 DCU PyTorch/Kineto 版本支持，异步 kernel 的关联不一定完整；若模块设备 self 时间为零，并不证明模块没有执行设备计算。请结合子算子和 trace 检查，不要把模块 self 直接解释成硬件独占耗时。模块 hook 会增加开销，此分析用于定位问题，正式成绩仍以未启用 profiler 的测试为准。

时间口径：self 是事件自身的时间，total 包含其子事件；百分比分别以所有事件的 CPU self 时间之和、设备 self 时间之和为分母。total 有嵌套，跨行相加可能超过 100%；CPU 与设备时间各自统计，不能相加当成墙钟时间。异步执行、并行及 profiler 开销也意味着事件时间和不等于同步墙钟时间。`contest_generate` 是包住生成和结束同步的标记；CSV 主要按算子聚合，不自动拆出 prefill 和 decode。若设备时间为零或缺失，程序会警告，需检查服务器 PyTorch/Kineto 的 DCU 支持，不能将零当作性能结论。

Profiler 不修改比赛测试器，也不会取代最终提交要求的原始 JSON 和完整测试日志。
