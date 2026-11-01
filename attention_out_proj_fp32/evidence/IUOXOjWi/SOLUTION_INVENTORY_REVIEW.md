# P0 shape/solution inventory 复核

结论：**P0 枚举接口能力通过；整体 NEED MORE EVIDENCE**。尚未执行候选 GEMM，不能判定任何 index 更快或数值合格。

原包 `shape-inventory-20261101T100012Z.tar.gz` SHA256 `f703b49d8f278dd5aebe473ba03085a4036c566b938a7ab505233a2bb1be8223`，完整小包随本目录归档。运行提交 `195e71f76a42f0314155c6d509641c8fcb820718`，退出码0、status=enumerated_only，编译/create/destroy/count/list 均成功。

本地独立验证 wrapper source SHA256 与运行 Git blob 一致、ELF 二进制 SHA256 与记录一致、14 个安装头文件 SHA256 与此前回传头文件包一致。24组/7种 M 的列表数量、返回数量、去重数量全部为152；24个列表完全相同。TF32=false、precision=highest。编译日志只有已记录的弃用警告，未被改成其他接口调用。

|实际 M|真实 tensor 组数|API 返回索引数|count query host 中位数 μs|list query host 中位数 μs|
|---:|---:|---:|---:|---:|
|1|3|152|763.952|639.402|
|4|6|152|757.1175|635.1965|
|8|3|152|760.412|635.792|
|32|3|152|771.202|642.681|
|128|3|152|773.482|631.081|
|256|3|152|778.632|630.141|
|2048|3|152|809.582|660.902|

完整索引在原 inventory.json，摘要在 solution_inventory_summary.json。相同列表不证明每个 solution 的真实调用一定成功；需要实际状态与输出验证。不将“API 返回152项”改写为“152项候选已通过”，也不能视作 Default 自动选择的 solution id。

这些是枚举查询的 host 时间，远高于约20–30 μs 的 decode kernel 预算，因此枚举必须离线完成。它们**不是**已缓存固定 index 的 native dispatch 成本，不据此将 native route 判为 NO-GO。dispatch/wrapper 成本仍待测。

## 下一步：仅数值门，不计时

从12组 decode 的共同候选列表排序后，固定取8个等间距位置，得到：`8880,8958,9187,9325,9452,9599,9751,13246`。它们仅由本轮真实 Attention inventory 产生，没有复制历史 MLP index，也没有性能排名或最快假设。选择器对原包及稀疏交集的本地检查通过。

`native_numerical.cpp` 使用目标声明的 rocblas_gemm_ex，以全FP32、同T/N/ld/alpha/beta/C-D alias/atomics_allowed、flags_none，在当前 stream 调用明确 index。**不修改模型、residual、MLP、SDPA、QKV、RoPE、KV或计时口径**。这是独立固定输入数值工具，不是局部接入。

每个真实decode tensor先运行当前 ATen F.linear Default reference + 2次 Default control，保存完整输出及漂移。最多8候选，每候选每tensor最多3次；首次状态/finite/逐位比较失败即停止该候选在该tensor的后续重复，保留完整有效输出和精确误差。全部最多324次GEMM，未执行任何候选性能计时或模型A/B。只有12组均3次与固定reference逐位相同，才记为初步decode数值survivor；这不是完整数值或性能验收，prefill/logits/token仍待验证。

既有 Default 漂移不作容差，不放宽门槛。若候选输出不同，记录 differing elements/max abs/max rel并停在数值门。候选输出不回注模型，因此本阶段不能回答位差异是否影响logits/token。8个候选全失败只对这8个判NO-GO，不能据此穷尽152项或宣称Default最优；不自动扩大候选集。

编译限90秒、数值阶段软限120秒、外部总限240秒+10秒终止宽限；成功/失败均保留结果包。目标编译和候选运行尚未执行，本地仅完成Python语法/help、候选选择检查和Bash语法检查。

```bash
set -euo pipefail
cd /root/attention-out-proj-fp32
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
git pull --ff-only origin feat/attention-out-proj-fp32
bash attention_out_proj_fp32/run_numerical_gate.sh
```

脚本默认使用首轮capture和本轮inventory的确切原目录；如目录已移动，可用参数1指定capture run，参数2指定inventory.json。打包路径 `progen2-contest/numerical-gate-*.tar.gz`。回传后先在CPU独立复算完整输出与数值报告，不自动计时。
