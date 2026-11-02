# Server run

确认本分支已推送后使用。远端状态以交付消息中的commit为准。不要在未确认的脏工作区覆盖/stash/reset；Git报错后先处理实际原因。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin exp/mlp-fp32-gemm-native
git switch exp/mlp-fp32-gemm-native
git pull --ff-only origin exp/mlp-fp32-gemm-native
git status
git rev-parse HEAD
git rev-parse origin/exp/mlp-fp32-gemm-native
ls -lh mlp_native/native.cpp mlp_native/runtime.py mlp_native/solution.py \
  tools/run_mlp_native.py tools/mlp_native_worker.py tools/review_mlp_native.py
python tools/check_mlp_native.py
# 使用模型原有Python/HIP环境；不安装/升级依赖，不更改FP32策略。
# 如Torch未正确发现DTK，用实际路径明确指定，并同时保证Torch使用同一工具链：
# export ROCM_HOME=/实际DTK路径
# export MLP_NATIVE_DTK_ROOT="$ROCM_HOME"
MAX_JOBS=1 python -u tools/run_mlp_native.py --stage all
```

首次本地分支不存在时，`git switch`在fetch后通常自动追踪同名远端；若Git因多远端歧义拒绝，使用`git switch --track origin/exp/mlp-fp32-gemm-native`。不要加`--force`。

启动器在每个实验子进程导入Torch之前显式设置`PYTORCH_TUNABLEOP_ENABLED=0`和`PYTORCH_TUNABLEOP_TUNING=0`；原继承值及子进程值写入manifest，不更改父shell或逐模块切换。仍检查实际native binding的状态，未生效就停止。

程序打印`SESSION=/本轮实际路径`、各阶段BEGIN/END、最后`ARTIFACT=...tar.gz`。screen子进程的编译与逐候选进度在`screen.stdout/stderr`，不是程序卡死时自动重跑。构建仅转换实验源码并用主机C++编译，不转换DTK头文件、不编译多架构设备Kernel；新版本使用新的构建缓存键，保留旧缓存和原始失败目录。完整流程可耗时数分钟或更久，取决于实际候选数；只做固定一次枚举、pilot和最多两次候选确认，不自动重试或搜索新参数。

只想先筛选、不自动启动模型阶段：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin exp/mlp-fp32-gemm-native
git rev-parse HEAD
ls -lh tools/run_mlp_native.py tools/review_mlp_native.py
MAX_JOBS=1 python -u tools/run_mlp_native.py --stage screen
```

后续精确恢复模型阶段（前提是同一commit、源码、git status，Gate2通过，且此前没有模型phase目录；不覆盖已有失败结果）：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin exp/mlp-fp32-gemm-native
git rev-parse HEAD
ls -lh tools/run_mlp_native.py tools/mlp_native_model.py
MLP_NATIVE_RUN=/填写本轮打印的实际session路径
MAX_JOBS=1 python -u tools/run_mlp_native.py --stage model --session "$MLP_NATIVE_RUN"
```

只读离线检查本轮数据（重新生成派生review/REPORT/index，不修改原始采集文件）：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin exp/mlp-fp32-gemm-native
git rev-parse HEAD
ls -lh tools/review_mlp_native.py
MLP_NATIVE_RUN=/填写本轮打印的实际session路径
python tools/review_mlp_native.py "$MLP_NATIVE_RUN"
```

回传整份本轮`ARTIFACT`，含real-calls.pt、原枚举与逐候选数值/计时、MLP记录、所有已运行的模型result/日志/输出、manifest、脚本SHA和报告。不要只回传Markdown。无需权重文件本体，但真实样本包含三个MLP层权重，包可能有数百MiB。若额外离线复核后需回传新派生报告，连同本轮原包一起提供；不要替换成旧session。
