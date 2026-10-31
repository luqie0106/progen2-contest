# 跨次完整生成的层边界变化检查

上一轮固定第0/13/26层操作数未观察到回放波动，但该次完整生成仍在sample4第100步选D。下一轮将相同FP32 Token历史下的多次完整生成相互比较，观察第100步各层输入是否已经不同。本工具不重复执行Attention子算子，也不截取sample4作为模型输入。

`tools/trace_precision_boundaries.py` 分别在独立子进程加载baseline和attention FP16候选，每个角色先预热2次，再共享历史生成3次，均到第100步。每层记录完整B8：block输入、归一化输出、QKV投影、进入_attn的Q/K/V（包括完整历史KV）、Attention输出、输出投影、MLP输出及block输出；还保存最终归一化与lm_head输出。记录实际shape、dtype、stride、storage_offset、scale、因果mask及可选mask；不转换低精度计算路径。所有原始CPU张量保留，预计总磁盘约2–3GB，不含压缩包。

summary逐角色、逐轮与该角色第1轮比较，保存所有边界的差异元素数、最大绝对差和布局变化，并列出首次变化边界及第100步E−D/实际赢家。第1轮是比较基准，first_changed为null不代表它与此前运行或另一个角色相同。

观测点顺序不是因果证明。特别是K/V包含早先生成步骤的缓存：第100步的key首先不同，可能源于更早步骤，不能直接断言第100步的投影/Attention是根因。CPU拷贝和Hook会改变时序；控制与候选在不同进程/时段运行，没有ABBA交错。

## 服务器步骤

```bash
cd /root/progen2-precision-review
git status --short --branch
git fetch origin codex/low-precision-review
git switch --detach origin/codex/low-precision-review
git rev-parse --short HEAD
ls -lh tools/trace_precision_boundaries.py tools/check_precision_boundaries.py
python tools/check_precision_boundaries.py
df -h /root/run

# 确认DCU空闲后执行
python -u tools/trace_precision_boundaries.py \
  --source-run /root/run/precision-point-repeats/20261031T074327Z-detached-5z8rlx8k \
  --repeats 3 --warmup 2 \
  --output-root /root/run/precision-boundaries
```

源码使用当前工作树baseline/quant_components，资源与设备沿用明确source-run；参考文件复制到本轮目录并核对hash及Torch/HIP/设备名。工作树应干净，更新失败时先处理，不自动覆盖本地改动。不同模型结构/未走原生顶层forward的实现不在本轮支持范围。

输出本轮实际目录后做离线核对：

```bash
python tools/trace_precision_boundaries.py --check /填写本轮实际目录
```

检查从原始张量重算跨轮摘要、文件hash、完整batch与边界覆盖，并核验生成输出确实使用固定参考Token。检查通过后再打包该目录。检查会在CPU同时载入基准和当前轮张量，需预留约1GB以上额外内存；不占用DCU。

CPU测试使用两层轻量模型驱动未修改的baseline generate，覆盖B8、全部边界、强制历史、受控差异识别、原始文件重算、参考hash不符和异常后的Hook/方法恢复。真实DCU及27层覆盖仍以服务器本轮结果为准。
