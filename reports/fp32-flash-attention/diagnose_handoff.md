# 单失败样本 DIAGNOSE：执行交付

日期：2026-11-01。依据决策提交`bec5c98f2cb5056204523639f5343c1c1920ae43`，用户已要求执行DIAGNOSE。本文件只记录本地准备和上机范围；无服务器新产物回传前，原数值结论仍为 **NUMERICAL_FAILURE**，诊断状态为 **INCOMPLETE**。

## Confirmed

- 准备前共享checkout位于`feat/position-state-cache`、HEAD=`e34c174eb9429f9756983f357f47f69ca677f71e`，工作区干净。安全切回`feat/fp32-flash-attention`的`bec5c98`后工作，保留另一分支引用和提交，不建立worktree，不使用reset/clean。
- 原失败归档SHA256为`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`，tensor SHA256为`9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`。代码核验这些值，并核验原型、协议、运行器和已验证资源检查脚本的原字节。
- 新代码只位于`experiments/fp32_flash_attention/diagnose/`：AST构建器、单独命名的capture/tree诊断模块、保守IR审查、限时运行器、handoff生成器、CPU检查和README。`fp32_forward.py`、`NUMERICAL_PROTOCOL.md`、Math参考及任何集成源码不改。
- 原型和Math SDPA先各重放2次，必须逐bit匹配保存输出；输入从保存张量恢复到原stride/offset，逐bit核对，不调用随机生成。
- Capture保持BM16/BN32/D128和原grid，只观察Head10/Query0–15/Key0–31的U/S/M/E/L/N/A；完整O仍按原计算写回。去插桩后的AST必须等于原函数，全部输出与原型逐bit相同，并通过当前编译TTIR/LLVM算术检查，才能做后续控制链。
- 控制链最多8条、每条2次。pre/post-scale、必要的D128、固定S的Softmax、固定E/L的PV/归一化和必要的tree均有独立来源标签。最多2类新诊断Kernel，无autotuning；不将诊断耗时当生产性能。
- 可选一次不强制decomposition的dispatch观察：opaque、不完整、不可用或影响输出时标为不合格。重建控制不改称厂商内部。
- 纯标准库supervisor执行900秒硬资源预算，含编译。超时仅对本会话创建的进程组发停止信号；终止未确认时明确记录。所有新文件/编译缓存/临时文件放在持久化data根下的唯一目录，无自动重试、删除旧产物或依赖修改。
- 无论完成或停止，保存状态、原始tensor/控制记录、当前IR及环境/资源/日志并输出归档路径；部分失败证据不丢弃。CSV中E/L明确为离线派生量，原Kernel没有PV前的归一化P。

## 本地验证

命令（CPU-only，不运行设备数学）：

```bash
python3 -B experiments/fp32_flash_attention/diagnose/check_host.py \
  --repo /Users/hualaiwu/Documents/progen2_contest
```

已检查Python3.10语法、AST去插桩等价及修改IEEE精度的拒绝、真实host调用参数数目/grid/指针绑定、既有IR自比较/SSA改名及数值变更拒绝、资源失败在Torch导入前停止，以及supervisor正常/错误/超时/仅自身进程组停止/终止未确认/部分归档的替身流程。没有执行GPU算术，也没有实际终止任何进程。

Handoff从干净的已提交实验分支生成，内含完整源码和commit/hash身份；无需推送或从远端拉取未发布源码。服务器入口仍由用户网页终端执行并回传，新设备测量不能由本地检查替代。

## Inferred

这一范围可以提供一次可审查的分段证据，不能保证厂商内部可见或唯一归因。保守IR检查可能因编译重排而停止；不因此放宽忠实性标准或增加插桩候选。

## Unknown / 回传后动作

目标编译、新会话重放、capture忠实性、实际中间值和控制结果尚未验证。采集完成也不自动宣称数值通过：需要回传归档后离线检查原输入/输出和IR身份、32个分数、Softmax/PV误差及来源标签，决定是否已有低成本修正方向或转PAUSE。不能忠实观测、无法区分阶段、遇资源/权限/重放漂移或达到预算即保存并PAUSE，不追加搜索。

本次不修Kernel、不改协议/参考、不重跑185组、不做Benchmark/Profiler、不接入模型、不push或merge。
