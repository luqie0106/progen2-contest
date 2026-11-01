# Attention RoPE 接入 integration：repeat.qmV3Vn

审查日期：2026-10-31。本次读取服务器回传产物并离线复算，没有在本地运行 DCU。

结论：本轮满足完整 Token 一致、各负载两次配对均正向及总体耗时减少的验收条件。
按用户授权，将 `exp/fp32-attention-rope` 真实 merge 回 `integration/fp32-optimized`。
当前优化入口为 `attention_rope_layout`；保留 `rope_fp32_fused_mlp` 作为旧组合对照。

## 实现及来源

- 运行提交：`de13eeff9e78dc73823df8ec9e37165deb79b961`，四阶段均为 `exp/fp32-attention-rope`。
- 组合来源：integration `40c8d8c` + Attention 功能分支 `262caa9`，组合 merge 为 `ab3af74`。
- A=`rope_fp32_fused_mlp`；B=`attention_rope_layout`。
- 两者固定 FP32、Math SDPA、native QKV、Expanded/Fused RoPE、custom GELU；compile/KV 优化关闭。
- 唯一运行时增量：RoPE Kernel 直接写完整 head，保留未旋转元素并省掉 Q/K 各一次 RoPE 结果拼接。
- 不改变 FP32 baseline、公共 generate 接口、公开测试及 Benchmark 的计时和一致率规则。
- 已跟踪工作区无修改；未跟踪项为 checkpoints 和 tunableop_results0.csv。文件存在不能证明运行时加载了它。
- 本包没有逐文件服务器运行时源码哈希、完整设备温度/频率或 TunableOp 环境记录；提交号和 metadata 不是独立源码字节校验。

## 完整生成及运行记录

四进程依次 A1→B1→B2→A2；每进程四个完整负载，每负载 3 次预热、5 次测量，无 Profiler。
北京时间约 13:10:27–13:26:44，四阶段时间无重叠，退出码为 0。
80 次测量全部与公开 FP32 参考一致，共 92160/92160 比较字符位置；重复位置不是独立统计样本。
所有逐次 time_s 均与日志对应，UTC 边界及 PID 检查通过。
10 份进程快照未见 Python 或停止任务；快照不能证明整个计时区间无外部争用。

本轮没有重采 HIP 算术产物或完整 logits。此前 pair.XQhZXH 的 HIP 位模式及完整
Token 诊断仍作为历史证据；完整 logits 非逐位相同，不将 Token 一致解释为所有中间值逐位等价。

## 无 Profiler ABBA

所有原始样本保留；均值单位为秒，下降为 `1-B/A`，正数表示 B 更快。

|负载 B/L/G|A 合并均值|B 合并均值|下降|配对 1 下降|配对 2 下降|A2/A1 漂移|B2/B1 漂移|
|---|---:|---:|---:|---:|---:|---:|---:|
|1/32/256|6.788975|6.521693|3.94%|3.43%|4.44%|+0.08%|-0.97%|
|8/32/256|6.815166|6.496890|4.67%|4.40%|4.94%|-1.65%|-2.21%|
|4/32/512|13.798993|13.093877|5.11%|4.03%|6.19%|-0.20%|-2.45%|
|4/512/64|1.764067|1.662509|5.76%|6.25%|5.26%|-0.93%|+0.12%|

A 全部 40 次合计 291.672005964909 s；B 全部 40 次合计 277.749691792531 s；
减少 13.922314172378 s，总耗时下降 **4.773277%**。
每个负载最慢 B 仍快于最快 A。存在进程间漂移，但本轮未改变配对方向；
不承诺固定百分比或跨环境稳定性，不将该加权总和解释为比赛评分。

前轮 repeat.eFfaMi 的 4.8735% 作为独立复验证据保留，不拼接两轮数据。
历史 pair.XQhZXH 的异常样本和总体退化结论也保持原样。

## 保存内容与复算

`original/repeat.qmV3Vn/` 保留完整四阶段原始 result.json、日志、进程快照、
commit、git status、结束时间、退出码以及 abba-review.json。
`sha256.json` 记录归档每个文件的 SHA256，便于核对原始字节。

在仓库根目录执行（仅 CPU 文件处理，不运行模型）：

```bash
python tools/check_attention_rope_abba.py docs/analysis/attention-rope-layout-qmV3Vn/original/repeat.qmV3Vn
```

本地补充检查：41 组 Kernel CPU 模拟、16 次 Attention CPU 前向、4 项组合构造/派发测试通过；
shell 语法和 git diff --check 通过。这些不替代服务器 DCU 验收。
