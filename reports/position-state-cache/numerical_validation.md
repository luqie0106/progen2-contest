# 数值正确性验证

> 后续服务器证据：`session-83f1hg7s`的A/B完整四负载各4608/4608，micro已完成；A1在预热前停止，尚无端到端成绩。以下首次交付状态保留作历史记录，最新结论与修复见[服务器故障复核](server_session_review.md)。

## 本轮实际执行

**Confirmed：CPU局部验证通过。Unknown：完整DCU四负载生成。** 不将两者合并为一次“数值已验收”。

本地命令：

```bash
cd /Users/hualaiwu/Documents/progen2_contest
/private/tmp/progen-attention-venv/bin/python tools/check_position_state_cache.py --output reports/position-state-cache/local_numerical.json
python3 tools/check_position_state_workflow.py
```

使用已有临时环境：Python3.12.14、Torch2.4.1、CPU，无HIP/CUDA/MPS设备，未安装完整transformers/tokenizers/triton环境或下载模型。检查只使用Torch张量、仓库源码与小型随机权重。原stdout/stderr已保存为local_check.txt；已有NumPy缺失提示，测试没有使用NumPy并以0退出。

| 检查项 | 实际结果及边界 |
|---|---|
| 位置值 | 20组逐元素torch.equal；不使用allclose或容差 |
| Prefill/Decode | offset0、单token与多token范围；P1/P32/P512、offset32/33/512/542/1023，边界1024 |
| Batch | B1/B8位置布局检查；位置本身形状[1,L]，未伪造为B行 |
| dtype/device/stride | 原路径与候选均long、CPU、[1,L]，stride完全相同、连续；storage_offset允许按view设计不同 |
| 命中 | 多次同范围复用storage；命中期间把torch.arange替换成抛错函数，get仍正常，证实命中不重建表 |
| 扩容 | 初始容量4，跨32/512/1024边界后与原arange完全相同；旧view在增长后仍有效 |
| 请求独立性 | 长范围后重回offset0及短范围，不存在累积cursor；两个helper对象存储独立 |
| 实际原模型forward | 从仓库提取ProGenModel.forward、ProGenAttention、ProGenBlock、ProGenMLP；2层、width64的小模型，16组prefill/decode/分块输入；隐藏状态及每层K/V严格相同 |
| 原模型不变 | A实例和类forward保持原对象；B仅实例绑定；显式position_ids绕过缓存、inputs_embeds及外部mask路径保留 |
| AST | 除position构造外节点完全相同、签名相同；不匹配源码及重复安装显式拒绝 |
| 候选入口 | 构造fixture验证cache挂到对应实例；候选继承父generate/reset，不复制生成循环 |
| Device变化 | CPU→meta→CPU仅验证分配/设备元数据及返回CPU后的值；**meta上不做数值比较** |
| 真正计算设备迁移 | **NOT_RUN**，无第二计算设备；完整集成Solution原地迁移不受支持，不能报PASS |

小模型使用原始attention，不是完整集成的HIP fused RoPE/GELU，更没有验证公开四负载Token；随机小模型的hidden/KV相同只支持局部语义。

本地离线workflow fixture测试还确认：完整输出与same/total标志冲突时门禁拒绝；Benchmark有不一致测量时汇总拒绝；全部80条虚拟ABBA行被保留，均值计算符合fixture预期。**这些fixture不是真实性能结果。**

## 完整生成：尚未执行

| 负载 | B | P | G | 候选same/total | 本轮状态 |
|---|---:|---:|---:|---|---|
| load1_b1_l32_g256 | 1 | 32 | 256 | 未测 / 256 | NOT_RUN |
| load2_b8_l32_g256 | 8 | 32 | 256 | 未测 / 2048 | NOT_RUN |
| load3_b4_l32_g512 | 4 | 32 | 512 | 未测 / 2048 | NOT_RUN |
| load4_b4_l512_g64 | 4 | 512 | 64 | 未测 / 256 | NOT_RUN |

服务器工具实现（尚未硬件执行）：先运行`check_position_state_cache --device cuda:0`，再在两个独立进程分别加载原集成A与候选B，按原官方输入、validate_prefixes/validate_outputs及逐字符规则检查四负载。保存所有输出、same/total和零基差异位置，并与彼此及公开参考双重比较。A/B各应4608/4608。

任一失败立即终止后续微基准/Benchmark，保存失败阶段与日志；不调容差、不自动重试。首个不同Token可由outputs.json直接定位。若出现真实失败，最早Position与Layer的进一步硬件诊断仍需失败产物和单独分析，本轮没有捏造层级定位结果或预先承诺问题不存在。

来源门禁要求分支、实际Git SHA、受跟踪源码哈希固定；实际模型源文件与所审查文件相同；实际FP32/Math SDPA/native/grouped QKV/RoPE/GELU身份成立。微基准和性能worker还要求同一源码/环境的numerical_gate.json。运行方式见RUNBOOK，不能把历史集成一致率视为本候选结果。
