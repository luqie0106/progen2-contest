# 服务器拉取、执行及返回结果

仅由用户在服务器执行。按后续指示采用远程分支，不提供离线传输包。先确认没有其他正式测试占用DCU；本流程会执行完整生成和ABBA，不能与其他正式性能任务并发。

## 1. 同步指定实验分支

```bash
cd /root/progen2-contest
set -e
git status
git branch --show-current
git remote -v
# 先看状态；存在未提交代码或其他人暂存内容时停止处理，不自动stash/reset。
git diff --exit-code
git diff --cached --exit-code
git fetch origin
# 若本地尚无同名分支，git switch会跟踪origin同名分支创建。
git switch feat/position-state-cache
git pull --ff-only origin feat/position-state-cache
git status
git branch --show-current
git rev-parse HEAD
git rev-parse origin/feat/position-state-cache
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/feat/position-state-cache)"
git merge-base --is-ancestor 8a0d526b5f7ce49a30736d05c841aee093e30c01 HEAD
ls -lh position_state_cache/core.py position_state_cache/solution.py \
  tools/check_position_state_cache.py tools/position_state_worker.py \
  tools/run_position_state.py tools/bench_position_state.py
```

若本地同名分支已分歧、拉取失败或发现其他改动，停在该输出，不强制覆盖。命令不会checkout、pull或merge集成分支。核对HEAD与本轮最终交付SHA一致；服务器已有的模型权重和环境沿用，不安装/下载新的权重或更改系统配置。

## 2. 运行前核对设备和当前任务

```bash
cd /root/progen2-contest
ps -eo pid,ppid,stat,etime,args
python -c 'import torch; print("torch", torch.__version__); print("hip", torch.version.hip); print("device", torch.cuda.get_device_name(0))'
```

ps快照不证明设备在整个运行中独占；需确认实际调度。脚本使用官方configure_runtime设置项目自身缓存与测试线程，未改变系统配置，不清理其他实验缓存/产物。

## 3. 正确性门禁后串行执行

默认流程不导出Trace，不运行额外模块Profiler：

```bash
cd /root/progen2-contest
set -e
python tools/check_position_state_workflow.py
python -u tools/run_position_state.py --output-root data/position-state-cache
```

程序打印`EXACT_SESSION=/.../session-...`。一定保存这个本轮目录，不从latest或旧结果猜目录。步骤依次为：GPU位置层检查、小模型局部检查、A四负载完整正确性、B四负载完整正确性、比较公开参考和A/B、微基准、A1/B1/B2/A2正式Benchmark。四负载一共4608个输出位置/侧必须全部一致。

任一失败直接停止：没有后续性能、自动重试或容差放宽。原Benchmark不变；worker另外保留完整输出与首次差异坐标。元数据gate失败也应先分析，不绕过gate。

若本轮需要A/B B1/B8各8步的模块Profiler，**只选择下面这条替代上述run命令**，不要为增加报表重复跑默认全流程：

```bash
python -u tools/run_position_state.py --output-root data/position-state-cache --profile
```

只有明确需要逐事件Trace时，才在该命令额外加`--trace`。已有Profiler框架、correlation及accounting未改变；短窗口包含prefill，不是完整生成成绩。工具链准备完成但本地未在HIP执行，若遇到采集错误保留日志，不把失败视作数值/性能通过。

## 4. 只针对本轮目录离线汇总与交付

将下列路径替换为程序打印的完整EXACT_SESSION值：

```bash
cd /root/progen2-contest
POSITION_RUN='/替换为本轮打印的完整session目录'
test -f "$POSITION_RUN/manifest.json"
python tools/run_position_state.py --summarize "$POSITION_RUN"
cat "$POSITION_RUN/summary.md"
test ! -e "${POSITION_RUN}.tar.gz"
tar -czf "${POSITION_RUN}.tar.gz" -C "$(dirname "$POSITION_RUN")" "$(basename "$POSITION_RUN")"
ls -lh "${POSITION_RUN}.tar.gz"
```

`--summarize`仅重读指定目录，不推理、不选择旧结果。若流程未完成/数值失败，离线summary会拒绝不完整数据；仍可保留并打包失败session交回分析，不继续跑性能。

请回传整个session包：包含manifest、position-values、numerical-A/B、numerical_gate、micro、A1/B1/B2/A2原始result.json及日志/输出。若启用profile，也包含原CSV/metadata/层级及accounting日志（Trace仅显式选择时）。无需回传模型权重或缓存目录。

各负载每次耗时、same/total、mean、两组方向、进程漂移在summary.json；自动summary不直接判ACCEPT。结果回来后再据本轮真实测量决定ACCEPT、MICROBENCH_GAIN_ONLY、NO_PERFORMANCE_GAIN或NUMERICAL_FAILURE。
