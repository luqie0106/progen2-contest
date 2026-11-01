# 第二阶段：原生 FP32 Decode GEMV

独立实验，未接入模型。只覆盖 M=1/4/8、N=K=1536、无 Bias、连续 FP32 的真实 Decode 输入。
本机 CPU-only，尚无 HIP 编译、数值或性能验收结果。

固定两个候选，每个 block 256 threads：64 threads/output、4 outputs/block；256 threads/output、1 output/block。每个输出内遍历 K，用 FP32 fmaf 和 shared-memory 树归约；同一权重值复用于全部 M，不用 atomics、不转换权重、不使用量化或低精度。M 分别模板实例化，无自动搜索。这是实验设计，不保证比当前 rocBLAS 更快或逐位相同。

真实 capture 必须来自 a3defa5412172da20d87212f4174069a2ee0965d，12 个 Decode 样本：4 个负载 × 0/13/26 层。输入、权重、布局、bias、库存身份和文件 SHA256 均检查或记录。参考和所有运行输出保存；Default 重复控制也记录。每个候选每样本最多3次，出现差异即停止该样本的重复，不放宽逐位门。只有一个 M 的所有层/负载都通过3次，才成为该 M 的 survivor。

默认只做数值门：编译90秒，数值阶段120秒软预算，外层300秒硬上限加10秒终止宽限；失败保留日志和部分产物。计时不自动运行。未通过数值门也是有效实验结果，不修改数学设置继续尝试。

## 服务器运行数值门

以下 worktree 路径是新建路径；如已存在先检查并使用对应的干净工作区，不覆盖其他实验。提交/推送成功后才能执行。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin feat/attention-output-projection
git worktree list
# 首次创建；同名分支或路径已存在时停止并检查，不强制覆盖。
git worktree add -b feat/attention-output-projection /root/attention-output-projection origin/feat/attention-output-projection
cd /root/attention-output-projection
git status --short
git branch --show-current
git rev-parse HEAD
ls -lh attention_output_projection/run.py attention_output_projection/decode_gemv.hip
# 填入本轮审核的真实目录；不自动寻找最新 capture。
bash attention_output_projection/run.sh /root/attention-out-proj-results/capture.IUOXOjWi/20261101T092001.973644Z
```

请回传脚本打印的确切 tar.gz，无需重复传真实 input/weight；reference 和 observed 完整保留在输出包。非零退出同样回传，不自动重试。

## 数值通过后才计时

`run.py --timing` 会重新跑数值门，只计时通过的 M/variant；需指定新的外部输出目录并用 timeout 300s 包裹。性能阶段额外60秒软预算，每样本每候选12轮、正反交替顺序，比较 F.linear、预分配 native 与预分配 torch.mm。mm 控制本身必须先通过逐位门。正式运行前先审核数值包。

native 的 ctypes/launch 成本包含在 host_call；预分配对照只是帮助识别分配成本，不代表模型集成收益。wall 含 event 提交与同步，event 含 Host 供给气泡，均不是纯 Kernel 时间。没有 Profiler 新证据时不得宣称已减少实际 Kernel 数或核函数净耗时。单次配对诊断不外推端到端秒数。

本阶段不改 Prefill 布局、不做 Host 调度优化或 hipBLASLt 接入，不更改 MLP、集成入口、公开测试、精度设置或残差顺序。
