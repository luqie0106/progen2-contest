# session-yws0fyxx 启动失败与修复

结论：**ENVIRONMENT_BLOCKED**。失败仅发生于environment阶段，没有进入native_build、真实MLP采集、候选枚举或计时；不能判定原生GEMM失败或无收益。

原始回传：`data/data/mlp-native/session-yws0fyxx`及同名`.all.tar.gz`，运行提交`ee1ae9a383f1a8d85f2ea9a4f9735dbf2eec1c12`。原始文件未修改。核对原manifest的worker、environment、driver源码SHA256均匹配该Git提交。

实际环境：Python3.10.16 / Torch2.4.1 / HIP6.1.25065 / DTK25.04 / BW gfx936，80个计算单元。FP32策略为allow_tf32=false、highest；TunableOp binding存在，enabled=false、tuning=true。原环境记录没有显式设置两个PYTORCH_TUNABLEOP环境变量；不能将tuning=true表述为调优实际已经运行。

报错为`Require TunableOp/search disabled; no per-module toggles`。原脚本要求两个状态都false，却未在新进程启动时明确设置，导致该环境在初始检查中停止。这是实验启动配置遗漏，非模型数值或性能失败。

修复：driver为screen及所有numerical/ABBA子进程统一传入显式环境：

- `PYTORCH_TUNABLEOP_ENABLED=0`
- `PYTORCH_TUNABLEOP_TUNING=0`

变量在子进程导入Torch之前生效；manifest逐进程保存原继承值和实际传入值。父shell、LD_PRELOAD及其他已有环境保持；不调用任何逐模块enable/tuning setter，不修改数值/性能门槛，require_runtime原检查保留。

本地13项检查通过，包括真实新Python进程在Torch导入前看到两个0、继承配置不被修改、回放本轮enabled=false/tuning=true仍被拒绝；语法及git diff --check通过。这是本地启动编排回归，不能证明DTK实际binding已接受环境变量或后续HIP编译/候选运行成功。

下一步在同一独立实验分支拉取修复，使用默认启动命令产生**新SESSION**。保留本次原始失败目录；不修改原报告为成功，不使用`--stage model --session`继续此未通过screen的旧目录。完整进入目录、拉取、运行和离线检查命令见RUNBOOK.md。
