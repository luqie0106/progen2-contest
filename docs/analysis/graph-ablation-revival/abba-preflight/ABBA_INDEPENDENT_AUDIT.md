# ABBA 执行前源码身份审计（2026-11-02）

审计基点：`50a15d612d1c240e2a80bd1d5b169dbef4c4ce9a`。
接受的源码起点：`f98e6f4cf3dd3dade921986814881c8eaf08ff02`。
结论：两者计算、实验协议、输入及正式检查器完全相同，可以作为后续执行源码起点；这不是新增 DCU 数值或性能通过结论。实际执行 HEAD 必须由服务器再次记录，不能预填为本报告提交或旧 screen HEAD。

## 完整历史与差异

`git merge-base 50a15d6 f98e6f4` 等于完整基点 SHA。
全部新增提交如下，都是单父提交，没有非线性历史或 merge：

1. `efbf8757051a5863fa69c6272e1b68bded62b815`，父为基点：归档四轮 screen 解码证据、独立复核脚本和报告。
2. `f98e6f4cf3dd3dade921986814881c8eaf08ff02`，父为 efbf875：补全原始 worker 日志，只保留解码后的归档证据。

完整父链见 history.txt，所有实际变更见 changed-files.txt。变更全部位于 docs/analysis/graph-ablation-revival/。492 个非 docs 文件均逐个读取两个提交的 Git blob，SHA256 相同，见 source-identity.json；包括 reports/、模型实现、候选、输入、权重清单、benchmark/public_test 和工具。新增独立脚本 verify_evidence.py 不在运行器或正式复核器调用链内，只重算已经回传的四轮 screen；它不能充当 ABBA 判据。新增 .gitattributes 仅对归档证据禁用文本转换和文本 diff。

文档差异：ABLATION_RESULTS、CURRENT_GRAPH_INVENTORY、NEXT_DECISION 更新 screen 审查状态；REVIEW_20261102 新增回传审查；证据目录添加原始解码文件。没有修改 ABLATION_DESIGN.md。旧版数值证据不完整的 screen 仍只作历史记录；新版 screen 也始终 INCONCLUSIVE。

## 逐项核对

| 项目 | 静态结论及具体路径 |
|---|---|
| 完整 A/control | graph_ablation/solution.py 的 make_step(control) 保留 Integrated._step；所有组统一预备 729MiB 备用 QKV；不能把 A 的绝对时间当正式入口成绩 |
| revive_double_add | 唯一 step 替换为 nan-right 顺序双 Add；先 out+MLP 再加 h；保留 FP32 两次舍入及 NaN quiet/选择；residual.py、编译参数与历史移植均未变 |
| no_joint | 仅将 _rope 绑定为 separate，两次 _single 调用原 rotary body；不启用双 Add，不关闭其他特性 |
| Prefill/Graph | 继承完整 Integrated 的 Prefill、capture、请求生命周期；capture 异常抛出，无 eager fallback |
| 独立会话 | run_graph_ablation.py 对 ABBA 强制单候选，双 Add 不允许叠加；每阶段 subprocess.run 新启动 graph_ablation_worker.py，A1/B1/B2/A2 串行 |
| 输入/数值 | 相同 seed=20261102、四公共完整 Token 4608 位置、五生命周期请求；RoPE 全组合原始位模式、双 Add 编译门/108 层边界均保留，离线逐位比较；不修改阈值 |
| 计时 | 原 tools/benchmark_inference.py；每进程两个负载 B1/L32/G256 和 B8/L32/G256；warmup=3/repeat=5；完整 generate 含 Prefill；观察写盘位于原计时外 |
| 性能门 | graph_ablation_common.classify：总体降时严格 >1%；B1进程均值<A1、B2<A2；max(全部10个B)<min(全部10个A)。反向对称，否则 INCONCLUSIVE |
| 统一晋级 | 两规定负载都通过才可进入后续 four 阶段；单 Load 研究性正向不改变门槛；本轮不执行 four |
| 证据/复核 | identity 前后及 worker 一致；环境/模型/Tokenizer/原生库一致；保存全部样本及 outputs、runtime、环境、数值 JSON、编译产物、日志、manifest；review 重新计算原始位模式和判定 |

“镜像”在原检查器的实际实现是 B1 对 A1、B2 对 A2；不是跨候选共享 A，也不是根据结果挑配对。没有发现任务描述与冻结规则的实质冲突。

## 执行编排问题与最小修复范围

原设计文档的示例虽然保存 RUN_RC/REVIEW_RC，但归档后未据此退出，也未记录归档 SHA256；时间戳秒级目录、tee 重定向和 tar -czf 可能覆盖同名外层文件。原 ABBA 简例也未完整保存失败证据。没有发现文件名异常转义。运行器自身拒绝已有运行目录，finally 保存报告/manifest；最终复核失败返回非零。

本目录 run_two_abba.sh 只增加外层执行编排：持久化目录唯一分配、独立两候选、精确保留 pipeline 两端退出码、离线复核后的完成状态检查、先归档再阻止下一项、tar 失败检测及 SHA256。它不改任何现有 Python、候选、计时或阈值。数值/环境/完整性失败停止；性能 INCONCLUSIVE 或反向结果只要完整性通过，可以归档后继续 no_joint。

## 本轮验证与未验证

已有 check_graph_ablation.py 的九项本地契约测试通过（exit 0）；仅本地 CPU/合成证据，不是 DCU 验收。正式执行前仍需服务器核对完整 HEAD、允许的工作区状态、权重和 Tokenizer 哈希、Torch 2.4.1/HIP 6.1.25065/gfx936、严格 FP32/TunableOp 关闭及独占空闲窗口。所有 worker 必须使用同一版本。

真实 DCU ABBA、当前模型资产、设备捕获/生命周期、数值、性能、原始归档和逐 Load 判断：本轮均 NOT_VERIFIED；不使用旧 screen 填补。本机没有目标硬件或已连接的远程执行通道，需操作者执行服务器命令并返回本轮确切目录。

## 本地 Git 操作事故与恢复

初始主工作区在 feat/mlp-block-dispatch@b526f9b50392413724114892d0868e5da9cd48c7，干净。切换目标分支因已被 /private/tmp/progen2-graph-ablation-revival 占用而失败；同一命令没有 fail-fast，后续 pull 误将本地原分支快进到 f98e6f4。没有推送。经用户明确授权，确认工作区/引用未变化后，分离检出、带旧值比较的 update-ref 恢复原引用，再检出原分支。恢复后 HEAD=b526f9b，干净且与 origin 一致。未删除提交或用户文件；main/integration 未变。之后所有本任务文件仅写入已有、原本干净的实验工作区。

外层脚本验证：bash -n 与 git diff --check 通过；四项命令替身测试验证完整但性能 INCONCLUSIVE 时两候选顺序运行、运行失败/复核失败/tar失败时只启动第一候选并保留原始文件。前三种能成功归档的路径也检查了归档 SHA256 文件存在。均不是 DCU 测试。
