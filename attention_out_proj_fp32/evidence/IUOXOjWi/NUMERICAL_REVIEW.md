# 严格 FP32 数值门审核

整体结论：**NEED MORE EVIDENCE**。8个候选均不能作为通用decode替代：M=1/4首输出逐位失败，不进入这些shape的性能测试；M=8有独立合格的shape子集，可进入仅M=8的小预算微基准。未放宽任何数值标准。

## 原包与身份

- 原包 `numerical-gate-20261101T100923Z.tar.gz` SHA256 `e644cc8867202df3d25cb58a8b5b9d8c4b643fbd17d71720565027d5c88112bc`，完整包随目录归档。
- 运行提交 `6176b9b0ad934aa336bdcb877272dd505b74b3cd`，Torch2.4.1/HIP6.1.25065、TF32=false/highest，环境无已记录的调优覆盖。
- 退出0、numerical_only_complete、build/create/destroy均0。144次候选调用全部status0/finite，没有性能计时或模型A/B。
- inventory.json SHA256与前轮原件相符；2份native源码SHA256与运行Git blob相符；保存ELF的SHA256与记录相符。
- 本地CPU独立读取12份reference、24份Default control、144份candidate输出，重算**168次**比较的finite、differing elements、max abs、max rel，全部逐项等于服务器报告。没有CPU重算GEMM，没有因Default漂移放宽门槛。

## 按实际 M 拆分

|实际 M|真实tensor组数|每候选实际输出数|候选逐位结果|Default control|
|---:|---:|---:|---|---|
|1|3（层0/13/26）|3，各组首次比较即失败|8个候选均失败|6/6不位同|
|4|6（两个B4负载×三层）|6，各组首次比较即失败|8个候选均失败|12/12不位同|
|8|3（B8负载×三层）|9，各组3次|8个候选全部9/9位同|6/6位同|

共72次候选比较位同，全部来自M=8；另72次不位同。M=1/4首次失败后按门停止相应tensor上的后续重复，故不能声称已验证这些失败候选的重复稳定性。M=8三次均与同一reference位同，因此也逐位稳定。

|solution|M1/M4最大 differing elements|最大abs（全部输出）|最大rel（全部输出）|
|---:|---:|---:|---:|
|8880|1663|1.9073486328125e-06|0.00010487676627235487|
|8958|1646|3.814697265625e-06|0.00042021219269372523|
|9187|1637|1.9073486328125e-06|0.0001945903932210058|
|9325|1798|1.9073486328125e-06|0.0001945903932210058|
|9452|1632|1.9073486328125e-06|0.00010487676627235487|
|9599|1701|3.814697265625e-06|0.00021010609634686261|
|9751|1657|1.9073486328125e-06|0.00021010609634686261|
|13246|1722|1.9073486328125e-06|0.00042021219269372523|

完整逐tensor/逐次误差见 numerical_audit.json 和原包numerical.json；完整输出均保留。没有把差异输出回注真实模型，**尚不能回答其是否改变logits/token**。本轮没有候选短窗口模型token验证。

原工具的 `decode_bitwise_survivors=[]` 要求候选同时通过全部12组decode，它正确表示没有通用decode候选；本次离线按M拆分没有修改原报告或门槛。M=8子集通过全部三层/三次严格bitwise要求，可仅在该shape上做下一步实验；M=1/4方向对这8个候选判NO-GO，不自动扫描其余144项，不宣称Default最优。

## 下一步：仅M=8隔离微基准

`m8_microbench.py`固定使用上述8个候选，复用已验证的native二进制，并校验numerical.json、ELF和三份真实tensor的SHA256。启动后重新比较当前Default及候选，任一有限性/逐位检查失败立即停止。输出allocation和ctypes路由包含在候选host/wall测量内，与ATen Default相同地返回新tensor；不以预分配输出冒充可兑现收益。

每层12对重复；同一pair内AB/BA交替，候选顺序循环轮换，保留逐次raw数据。每轮另有Default/Default控制。三层总648次计时调用，外加有限预热/数值核验；不枚举更多候选。timing和Profiler trace分进程，三个原始trace分别覆盖层0/13/26，含Default和8候选，供kernel/correlation/allocator审核。Event跨度依然可能有host气泡，不把event值直接当纯kernel时间。**没有接入模型，也没有自动根据微基准宣布GO**。

本机完成Python语法/help、gate身份与真实tensor哈希绑定；目标测量尚未执行。每阶段外部timeout180秒+10秒终止宽限，失败即停并打包。

```bash
set -euo pipefail
cd /root/attention-out-proj-fp32
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
git pull --ff-only origin feat/attention-out-proj-fp32
bash attention_out_proj_fp32/run_m8_microbench.sh
```

原capture/数值输出目录已移动时，分别用脚本参数1/2指定含manifest.json的capture目录、含native_numerical.so的numerical result目录。结果包在 `progen2-contest/m8-micro-*.tar.gz`。回传后先复核pair原始数据与噪声、kernel和wrapper成本；仅有微基准收益仍不算端到端收益。
