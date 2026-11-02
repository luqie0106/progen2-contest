# 正式 DCU 数值门审核：两个冻结候选 NO-GO

运行包：decode-gemv-formal-20261101T134833.747696Z.tar.gz。
SHA256：`de82164b97d1a824c4ac35791481649c80b1572ec642f0a6cecbc313cde3924f`。
运行 HEAD：`fccd18e6b12c74fe8eda4999feb81dc1904612c6`。
原包保存于本目录 evidence/，下载原件保留于 C:/Users/wl/Desktop/运行结果/。

## 审核结果

**协议执行完整，候选数值失败。六个(M,variant)组均不晋级，停止本轮两个冻结候选，不执行性能计时。**

process.json记录worker_exited、退出0、completed=true、reviewable_complete=true；worker状态为numerical_failed。不是超时、编译失败或未完成。退出0只说明协议执行完毕，不代表通过数值门。

12个冻结样本全部覆盖，每个候选在每个样本首次比较即失败，按协议停止该路剩余重复。参考重复控制与候选独立判断：M1/4参考也失败；M8参考三层各3次全部通过，但两个候选仍失败。参考不稳定不豁免候选，也不能用它解释M8失败。

|M|路线|逐位通过/观察数|最大差异元素数|最大绝对误差|最大ULP|
|---:|---|---:|---:|---:|---:|
|1|参考重复控制|0/3|443|9.5367431640625e-7|1024|
|1|variant0：64 lanes×4 rows|0/3|1428|3.814697265625e-6|17408|
|1|variant1：256 lanes×1 row|0/3|1408|3.814697265625e-6|19456|
|4|参考重复控制|0/6|1881|3.814697265625e-6|1024|
|4|variant0|0/6|5667|5.7220458984375e-6|26112|
|4|variant1|0/6|5620|5.7220458984375e-6|19456|
|8|参考重复控制|9/9|0|0|0|
|8|variant0|0/3|11744|2.288818359375e-5|31693|
|8|variant1|0/3|11771|2.288818359375e-5|29389|

所有输出有限。表中各列是分别取最大值，不要求来自同一元素或样本；ULP仅作诊断，不作为放宽逐位门的理由。

## 身份与本地复核

CPU读取12份reference和42份observed完整输出，重新计算finite、int32位差、最大绝对误差、最大ULP和最大相对误差，与服务器记录一致；组合无重复/缺失，首次数值失败停止规则一致。相对误差统计复算只允许既有1e-6相对舍入检查，该数值不用于候选接受；其他诊断字段精确一致。

Kernel、runner及支持脚本/协议文件哈希与运行HEAD的Git blob相符；protocol哈希、12样本映射、编译选项相符，记录的各输入文件哈希与冻结值相符，服务器记录capture_hashes_verified=true。完整原capture的12文件哈希已在上轮静态审计本地独立核实，本轮包不重复包含input/weight，不声称在本轮再次重读它们或重新计算GEMM参考值。

二进制哈希在包内复核通过：`9b9564d8262f29fc26b3f78d41bea73cba59470123324b3edf456c4c804b065e`，与前轮相同；源码仍为冻结版本。编译-O2/-std=c++17/-shared/-fPIC，dcc24.10.0-0 / clang15.0.0，Torch2.4.1 / HIP6.1.25065 / gfx936，FP32 highest，TF32=false，CPU threads=1。没有在本机加载HIP二进制。

本轮为正常完成路径，不能据此声称已实机验证timeout/TERM/KILL故障路径；该路径仍只有既有静态与模拟检查。

## 最终边界

survivors=[]、timings=[]、performance_authorized=false、model_installed=false。没有性能数据、logits/token候选A/B或端到端收益证据。无须再次运行本轮数值门，不修改两个候选，不放宽逐位要求，不自动增加搜索。

NO-GO仅针对本轮冻结候选，不证明所有原生FP32 GEMV、其他线程布局或Prefill布局联合优化无效。Prefill、MLP、残差、主集成入口、公开测试和精度设置均未修改。

可复算：

```bash
python attention_output_projection/audit_result.py \
  docs/attention-output-projection/evidence/decode-gemv-formal-20261101T134833.747696Z.tar.gz \
  --output /tmp/formal_numerical_audit.json
```

机器可读审核结果见 formal_numerical_audit.json。
