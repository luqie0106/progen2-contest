# 原生 FP32 Decode GEMV 数值审核：本轮两个候选 NO-GO

2026-11-01，运行提交 0f34bb9bfba2d3b9cd85f5d1ad8a5edd1b7e85f9。
原包 decode-gemv-20261101T124959Z.tar.gz，SHA256：
`9f6cfdc89e69dada4d2251357056838bd1bebcebb483d74838352758734656c4`。
原包保存于本目录 evidence/，本机下载原件在 C:/Users/wl/Desktop/运行结果/。

## 已验证

退出0，状态 complete_isolated_only，HIP 编译返回0；Torch2.4.1 / HIP6.1.25065 / gfx936，FP32 highest、TF32=false、CPU threads=1。
源码与 runner SHA256 分别和运行提交的 Git blob 一致；包内二进制哈希一致。本地未加载或执行 HIP 二进制。
12组真实 Decode 样本覆盖4负载×3层；读取包内12份 reference 与42份 observed，在 CPU 独立复算有限性、int32位模式差异数、最大绝对/相对误差。全部符合服务器记录，无重复/缺失组合，提前停止符合首次数值失败规则。
相对误差统计的CPU/HIP除法复算允许1e-6相对舍入差，仅用于审计统计，不是候选接受阈值；有限性、位差数、最大绝对误差精确相等。
输入文件哈希及 capture/manifest/inventory 身份来自运行记录；本轮未重新读取完整capture中的真实input/weight验证这些哈希，未重算FP32 GEMM参考值。

## 数值结果

每个候选在每个样本第一次比较即失败，停止该样本重复。Default M1/4 同样首次比较即漂移；M8 Default每层3次均一致。

|M|路线|通过/观察数|最大位差元素数|最大绝对误差|
|---:|---|---:|---:|---:|
|1|Default重复|0/3|454|9.5367431640625e-7|
|1|64 lanes×4 rows|0/3|1427|2.86102294921875e-6|
|1|256 lanes×1 row|0/3|1407|2.86102294921875e-6|
|4|Default重复|0/6|1688|3.814697265625e-6|
|4|64 lanes×4 rows|0/6|5677|5.7220458984375e-6|
|4|256 lanes×1 row|0/6|5646|5.7220458984375e-6|
|8|Default重复|9/9|0|0|
|8|64 lanes×4 rows|0/3|11744|2.288818359375e-5|
|8|256 lanes×1 row|0/3|11771|2.288818359375e-5|

所有输出有限，survivors=[]，timings=[]，model_installed=false。Exit code 0只表示采集流程完成，不代表数值通过。

## 决定

本轮两个原生树归约候选在严格逐位门下 NO-GO，不进入计时或模型接入，不自行设置新容差。归约顺序不同是潜在解释，不是已单独证明的根因；Default漂移也不能豁免候选。
没有候选设备计时、新Profiler、logits/token A/B或完整Benchmark，不声称任何性能收益或端到端下降。
这个结论只覆盖两个固定线程布局，不能外推所有FP32 GEMV或Prefill布局联合优化。Host调度和hipBLASLt仍仅为调查方向。

可复核：

```bash
python attention_output_projection/audit_result.py \
  docs/attention-output-projection/evidence/decode-gemv-20261101T124959Z.tar.gz \
  --output /tmp/decode_gemv_numerical_audit.json
```

完整分组误差在 decode_gemv_numerical_audit.json；现有集成入口和MLP dispatch均未修改。
