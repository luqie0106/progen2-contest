# 测试记录与性能分析

## 每次测试保存独立记录

服务器使用只读部署密钥即可拉取代码。`results/` 被 Git 忽略，不会随 pull 覆盖；每次执行下列命令会在 `results/runs/` 下新建带 UTC 时间和随机后缀的目录，避免后续测试覆盖之前的记录：

```bash
bash run_recorded_test.sh baseline
bash run_recorded_test.sh submission
```

也可以传入其他作品目录。每次目录包含 `run.log`、`metadata.txt`（提交号、工作区状态及退出码），成功时还有测试器原始 `result.json`。失败时保留本轮日志，不使用旧 JSON。脚本调用原有测试入口，因此依然会检查环境并运行作品的可选 `build.sh`。正式提交时，按比赛说明从对应两次运行中复制 JSON 和完整日志并改成规定文件名。

这些文件只保存在服务器本地，不会上传或自动备份。删除服务器目录、清理忽略文件（如 `git clean -fdx`）或未来上游开始跟踪同名路径仍可能造成冲突或丢失；请另行备份重要记录。模型权重不在仓库中，需在服务器另行放到题目包要求的位置。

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

输出位于 `results/profiles/` 下的独立目录。每个负载的 CSV 包含全部 PyTorch profiler 聚合事件，列出调用次数、CPU 和设备侧的 self/total 时间（微秒）及百分比；`metadata.json` 包含环境、代码版本、同步墙钟时间和参考结果一致率。可用 Chrome 的 `chrome://tracing` 或兼容的 trace 查看器打开可选 trace。分析整个生成过程可能占用大量内存和时间，必要时按负载分开执行。

时间口径：self 是事件自身的时间，total 包含其子事件；百分比分别以所有事件的 CPU self 时间之和、设备 self 时间之和为分母。total 有嵌套，跨行相加可能超过 100%；CPU 与设备时间各自统计，不能相加当成墙钟时间。异步执行、并行及 profiler 开销也意味着事件时间和不等于同步墙钟时间。`contest_generate` 是包住生成和结束同步的标记；CSV 主要按算子聚合，不自动拆出 prefill 和 decode。若设备时间为零或缺失，程序会警告，需检查服务器 PyTorch/Kineto 的 DCU 支持，不能将零当作性能结论。

Profiler 不修改比赛测试器，也不会取代最终提交要求的原始 JSON 和完整测试日志。
