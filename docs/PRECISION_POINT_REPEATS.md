# Attention FP16第100步重复定位

依据B8诊断：sample_index=4在第100步的FP32 E-D为+0.0003204345703125，attention FP16自由捕获为-0.0000152587890625，另一轮共享捕获为+0.0001373291015625。下一步区分同一固定Token历史下的运行变化与自由路径先前Token变化；本工具不声称定位了具体层或内核。

工具 `tools/repeat_precision_point.py` 复用指定FP32捕获，保留全部8条输入，生成到第100步即止。每个角色加载一次模型，先进行2次原生预热，再做10轮共享/自由捕获，奇数轮共享优先、偶数轮自由优先。FP32控制和attention FP16在独立子进程串行运行，不同时驻留两份模型。所有操作在计时外；100步窗口不代表完整256步一致率，运行顺序也未在FP32/FP16进程之间交错。

每轮保存完整Logits/Token/输出的CPU捕获，summary给出目标样本的E、D logits、E-D signed gap、两方top-1/top-2 margin、候选并集与误差；另列全部样本首次原始argmax分歧，以及到第100步前的目标样本/整个batch历史是否与FP32一致。共享路径保存的Token是强制Token，其argmax分歧从原始Logits重算。相同Token历史不等同于相同KV数值；隐状态/KV沿固定序列累积的误差仍存在。

## 服务器运行

确认队友和Benchmark/Profiler没有使用DCU后再运行。先检查工作树；有改动或拉取失败时停止处理，不自动覆盖。

```bash
cd /root/progen2-precision-review
git status --short --branch
git fetch origin codex/low-precision-review
# 该工作树此前为detached；仅干净且确认无本地工作时更新到已取回的分支
git switch --detach origin/codex/low-precision-review
git rev-parse --short HEAD
ls -lh tools/repeat_precision_point.py tools/check_repeat_precision_point.py
python tools/check_repeat_precision_point.py

# 以下开始使用DCU；复用上一轮已通过核对的明确参考目录
python -u tools/repeat_precision_point.py \
  --reference-run /root/run/precision-review/reference/20261031T065304Z-detached-a8_823id \
  --position 100 --sample 4 --pair E D --repeats 10 --warmup 2 \
  --output-root /root/run/precision-point-repeats
```

默认候选为当前工作树的quant_components，子进程显式设置PROGEN_QUANT_SCOPE=attn、PROGEN_QUANT_DTYPE=fp16；控制为同一工作树baseline且scope=none。加载原参考config中的资源和设备，核对Torch/HIP/设备名。参考路径必须为当前工作树baseline，拒绝跨路径静默替换。允许候选本轮捕获有分歧，不强制其与原生输出相同。

运行结束打印control/shared、control/free、candidate/shared、candidate/free各自E-D差值范围及负值次数。负值仅表示E低于D；赢家也可能是其他Token，须检查Top-K/argmax。差值为零的tie按allowed_ids顺序选择。控制出现Token变化也会保存，不能视为稳定FP32前提已成立。

用本轮实际打印的目录离线核对，不自动选择最新目录：

```bash
python tools/repeat_precision_point.py --check /填写本轮实际目录
```

该检查从捕获重新计算summary，核对参考SHA256、词表、形状、有限值、Token选择及输出；只读取自己生成的可信pt文件。原生预热不保存Logits，所有定位证据都来自Hook捕获，不能由此证明Hook没有影响原生运行。CPU测试覆盖两种角色、两种路径、轮次、signed gap翻转、历史偏离与篡改检测；DCU结果仍需服务器执行。

取回结果时，可将 `/root/run/precision-point-repeats` 打包到原项目目录后下载。保留旧B8诊断和本轮所有捕获，勿只保存终端范围摘要。
