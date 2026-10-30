# FP32 MLP 对照实验

在当前 feat/mlp-optimization 上迭代，复用 feat/mlp-fusion 的 GELU 实现。
原 baseline、模型源码、public test、Benchmark、Profiler 和 Compile 实现不改。

四组：eager、custom-gelu、compile-gelu、compile-mlp；仅接受 float32。
custom-gelu 仅融合激活，不是 GEMM epilogue 或两次 GEMM 的整体融合。
保持原 gelu_new tanh 公式，但 pow 的乘法链和 libdevice tanh 可能产生数值差异。
禁用 FMA 不能保证逐位一致；真实 DCU 和完整生成必须另行验收。

## 本地检查

从仓库根目录运行：

```bash
python tools/check_mlp_fusion.py
python tools/check_mlp_fp32_results.py
python tools/check_precision_diagnostics.py
git diff --check
```

CPU 检查不是 Triton/DCU 性能验收。设备检查覆盖尾部掩码及 B=1/4/8、
Q=1/32/512 等真实宽度的元素数量；完整模型检查另覆盖真实输入布局。

## 服务器运行（本地完成提交并推送后）

当前准备不自动提交或推送，远端尚无这些新增文件。
确认没有其他实验争用 DCU，进入原有 HIP Python 环境，然后：

```bash
cd /root/progen2-contest
git status
git branch --show-current
# 预期 feat/mlp-optimization；有源码改动或其他分支时先停止核对。
git pull --ff-only origin feat/mlp-optimization
git log -1 --oneline
ls -lh mlp_fusion/solution.py tools/run_mlp_fp32.sh tools/summarize_mlp_fp32.py
bash tools/run_mlp_fp32.sh eager
```

先检查 eager 自对照结果，再分别运行：

```bash
bash tools/run_mlp_fp32.sh custom-gelu
bash tools/run_mlp_fp32.sh compile-gelu
bash tools/run_mlp_fp32.sh compile-mlp
```

每次打印唯一结果目录。精度诊断覆盖完整四负载，要求候选与 FP32 baseline
及 public reference 全一致；不通过就停止，不继续计时。
随后 A1→B1→B2→A2 四个独立进程使用独立磁盘缓存；A 为 baseline，B 为候选。
正式 Benchmark 的计时、一致率、3 warmup/5 repeat 保持不变。
每个进程内固定原四负载顺序，保留 B1→B8 输入历史。
独立缓存不会清除操作系统/驱动的其他缓存，也不控制频率与温度。

最后检查完整输出、一致率、提交、配置和测量区间无新增编译/重编译/graph break。
各进程均值分别保留，负百分比代表耗时降低；不把轮内重复当作独立进程重复。
失败会返回非零并保留原始文件；不得删掉失败轮次拼接成绩。
这是预热后的性能对照，不测独立冷启动成本。

离线重新核对本次明确目录，不自动寻找其他历史结果：

```bash
python tools/summarize_mlp_fp32.py /本轮实际目录
```

精度诊断会保存完整 logits，可能占用较多内存和磁盘；它独立于正式计时进程。
Profiler 分析仍使用 td9gKR 的已回传结果，不在此 runner 中再次采集。
通过后才考虑 SDPA 组合实验；本分支不引入 Attention、KV、RoPE 或低精度变化。
