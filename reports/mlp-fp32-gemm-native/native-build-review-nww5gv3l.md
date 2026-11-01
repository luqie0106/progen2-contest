# session-nww5gv3l 原生构建失败

**ENVIRONMENT_BLOCKED**：TunableOp启动问题已实测修复；原生扩展编译失败，尚未进行真实MLP采集、候选枚举、数值或计时。不能解释为GEMM方案无收益。

原始包为`data/data/session-nww5gv3l.all.tar.gz`，SHA256 `51b1e15372ec8facf1e5f0d2594d03042308c43e21c4213864e3d9a135604bab`；实测提交`f6261253050e4e5430c1b3815c834da21bdc3e29`。原包未修改，7个索引文件SHA全部匹配；runtime/native/worker/driver源码SHA均对应该Git提交。复核JSON在同目录同名`.json`。

Torch2.4.1 / HIP6.1.25065 / DTK25.04 / BW gfx936，TunableOp实际enabled=false、tuning=false，FP32最高精度策略不变。首次实质错误：

```text
/opt/dtk/include/thrust/detail/execution_policy_hip.h:28:8:
error: redefinition of 'execution_policy_marker'
```

原构建把`/opt/dtk-25.04/include`传给Torch2.4 `load(extra_include_paths=...)`。其hipify会递归扫描该目录，而Torch内部忽略路径使用别名`/opt/dtk/*`，没有匹配规范路径。日志有1320条DTK头文件转换输出，生成了多份`_hip`头文件；错误栈混用原`thrust/detail/type_traits.h`与生成的`type_traits_hip.h`，出现重复定义。原`.cu`路径还让hipcc对gfx906/926/928/936多架构编译。

这是实验构建配置错误。修复仅改变构建方式：

- staged源改为主机`.cpp`。此扩展没有设备Kernel，只使用Torch HIP stream/guard及rocBLAS主机API；仍链接Torch HIP。
- `extra_include_paths=[]`，DTK include用普通C++编译器`-I`传入，hipify仅处理缓存内实验源，不递归处理DTK目录。
- 显式保留HIP平台宏与`-fno-fast-math`。数学运算、候选和验收门槛不变。
- 缓存键包含构建策略，自动使用新缓存目录；不复用失败的旧native.hip，不删除旧缓存或系统头文件。

旧日志证明有DTK目录转换输出，不能仅凭这些日志保证其余系统头文件完全未变。修复不尝试自动回滚系统目录；下一轮若仍有头文件错误，保留完整日志再判断。

本地14项测试通过，新增测试实际运行Torch2.4 hipify，确认转换输出仍为主机`.cpp`、不会选择设备编译分支；DTK模拟目录中的头文件逐字节不变且没有新增文件。语法与git diff --check通过。这不代替真实DTK主机编译/链接与DCU验收。

复核命令（只读原包，派生JSON可写入新路径）：

```bash
python3 tools/review_mlp_native_build.py data/data/session-nww5gv3l.all.tar.gz \
  --output /tmp/mlp-native-build-nww5gv3l-review.json
```

下一步：拉取修复，按RUNBOOK新建SESSION重跑；不覆盖或续用本次未通过screen的目录，不自动切换后端或merge。
