# SDPA + compile MLP 消融实验

分支 `exp/sdpa-compile-mlp` 从 main 建立，合并 feat/attention-core 和 feat/torch-compile。
保持 baseline、原生模型源码、FP32、动态 KV Cache、generate 接口和计时/一致率规则。
组合入口继承现有 Attention 实验，先安装 SDPA，再仅编译 MLP forward。
不编译 Attention 或整个 Block；compile 原有禁止捕获 SDPA 的检查继续保留。

四组均使用相同模型、负载、native QKV layout，每负载预热 3 次、计时 5 次：

| 组 | 入口 | Attention | MLP |
|---|---|---|---|
| baseline | baseline | 原始 | eager |
| sdpa | sdpa_compile | 指定 SDPA 后端 | eager |
| compile | sdpa_compile | 原始 | compile-mlp |
| combined | sdpa_compile | 指定 SDPA 后端 | compile-mlp |

三个实验组共用同一组合入口，只有两个开关不同；原始 baseline 单独保留作锚点。
每组/每轮独立进程、独立编译缓存，记录 commit、配置、stderr、编译回调与结果。
默认两轮按 baseline → sdpa → compile → combined，再倒序运行，检查顺序漂移。
两轮共 8 次完整 Benchmark，预计需要数十分钟；第二参数 1 可仅跑正序探索。
没有自动重试或 eager 降级，强制后端不支持会直接失败。
`sdpa-auto` 仅表示自动选择，不能据此认定使用了 Flash。

服务器：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/sdpa-compile-mlp
git pull --ff-only origin exp/sdpa-compile-mlp
ls -lh sdpa_compile/solution.py tools/run_sdpa_compile_server.sh tools/check_sdpa_compile_results.py
bash tools/run_sdpa_compile_server.sh sdpa-auto 2
```

完成时自动离线检查和展示消融表。再次检查时将 RUN_ROOT 设置为本次终端打印的确切目录，
不要自动选取旧目录：`python tools/check_sdpa_compile_results.py "$RUN_ROOT"`。
检查验证全负载一致率、组配置、同提交和计时期间无新增编译回调；不据此宣称设备稳定。
对比 combined/sdpa 衡量 SDPA 下加 compile 的效果，combined/compile 衡量 compile 下加 SDPA 的效果。
两个单因素组分别与 baseline 比较。保留每轮结果，不把不同轮直接混为独立样本。
当前脚本仅跑完整 Benchmark，不额外采集 Profiler 或 Trace。任何性能结论等待真实 DCU 输出。
