# 执行编排最终整改审计（2026-11-02）

交付状态：READY_FOR_DCU 表示本地整改、测试、源码审计和正常推送已完成；不是服务器验收。当前没有已连接的真实 DCU 执行通道，本轮实际服务器 HEAD、设备数值、Graph、性能、原始设备目录和归档 SHA256 全部 NOT_VERIFIED。不得复用 50a15d6 screen 作为本提交 ABBA。

## Git 与修改范围

原准备提交为 9ba92feb55560aa76e0744d23b27ca13a512d232，原远端为 f98e6f4cf3dd3dade921986814881c8eaf08ff02。使用已检出实验分支的 /private/tmp/progen2-graph-ablation-revival；不切换或拉取到其他工作区，不改 main/integration。本轮新增提交只包含本目录的执行脚本、外层检查、故障注入、验证输出与审计文档。最终提交 SHA/远端验证由交付消息及 Git 记录给出，避免在提交内容中嵌入自身 SHA。

完整 diff 审查项目：

| 文件 | 实际变化 | 实验影响 |
|---|---|---|
| run_two_abba.sh | EXIT/INT/TERM处理；阶段/退出码保存；失败归档；外层身份/存储检查；归档读取和哈希验证 | 只控制何时启动/停止与如何保留证据 |
| execution_checks.py | 从原脚本移入同一资产、环境和完成状态检查；新增独立的Git/NFS检查 | 不调用新模型算法，不改变原review/classify |
| check_execution.py | 真正临时Git库测试、模拟挂载/空间测试、替身命令Shell故障注入 | 不导入Torch、不启动GPU；替身数据显式fixture |
| 验证与审计文档 | 保存本地验证命令/结果、归档边界和服务器步骤 | 不作为DCU数据 |

与 f98e6f4 比较，本目录之外无实际 diff；候选、Graph、控制组、原检查器、public_test、benchmark、输入、阈值全部未变。A1/B1/B2/A2、每进程独立、两候选不共用A、不叠加、warmup3/repeat5、严格>1%/两镜像/全部十样本分离以及两负载统一门均保持。性能 INCONCLUSIVE 允许继续第二独立候选，运行或完整性失败先保存再停止。不运行 four。

## 退出与中断

EXIT trap 从参数/路径检查起生效。SESSION 创建前失败只向终端报告最终退出码、失败阶段、实际HEAD和父目录，明确 EVIDENCE_DIRECTORY_NOT_CREATED，不声称归档。SESSION 存在后保留所有日志和已生成身份；退出摘要放在 SESSION.final-status.txt。预检或契约失败保存 stderr/log，并尝试一次独立 failure 归档。已尝试的失败 tar/哈希不覆盖式重试。

运行、tee、review、COMPLETE 均保存独立退出码，后者不将“报告成功输出但候选STOPPED”当完成。SIGINT/SIGTERM 返回130/143，向当前任务进程组发送TERM并等待退出，再尽可能保存证据，不留下仍在执行下一项的后台Python/tee。中断时未生成的worker退出码仍属缺失证据，不能据此宣称完整成功；中断/空间耗尽等也可能阻止归档，最终摘要与现有原始目录才是可用证据。

## 身份与导入检查

强制完整40位HEAD和目标分支；分别检查暂存区和工作区，拒绝二者相抵但仍有staged changes的情况。拒绝未知未跟踪文件；唯一非忽略文件例外是仓库根目录普通、非符号链接的 .tar.gz 数据包，永不作为模型输入。拒绝源码目录中被忽略的 .py/.pth/.so 与可直接导入的孤立 .pyc。既有虚拟环境、结果和运行缓存有明确记录的排除目录；它们不能被 PYTHONPATH/PYTHONHOME 注入路径，本轮拒绝这些非空变量及BASH_ENV，不静默清除。外层检查以Python隔离模式启动；模型worker调用仍保持原样。

保存实际源文件SHA256、执行器/检查脚本SHA256、导入相关环境、解释器及原运行器身份；模型、Tokenizer、Torch/HIP/设备、原生库与各worker环境证据沿用冻结实现。身份检查在设备预检前、每候选前后执行，原运行器仍在每worker前后复核。

## 持久化检查与容量

解析真实PARENT，要求位于 /public/home/xdzs2026_b0651 的真实路径内。新建前检查最近存在祖先的 findmnt 结果，新建后再次检查实际PARENT；只接受 nfs/nfs4，保存目标/source/options。overlay/tmpfs/ext4、软链接逃逸、findmnt缺失、不可写、空间不足均失败，不自动改规则或删除数据。最低预留10GiB用于原始数值/编译证据、两个累计归档及余量；这是执行存储预算，不是性能阈值。mktemp验证实际创建权限并分配唯一目录。

## 归档边界

每次归档固定当时的整个 SESSION：包含预检身份/环境/日志、对应候选原始结果、完整worker日志、manifest、离线复核及运行/review/COMPLETE退出码。第二份包含第一候选原始数据，故两包不是独立样本集合；只能按 revive_double_add/ 与 no_joint/ 目录识别、去重统计，不能合并重复计数。

归档外（与SESSION并列）：tar stderr、成员列表、读取检查日志、archive-status、.sha256、SHA复核输出、最终摘要和归档后身份检查。这些文件不宣称在对应归档内。tar完成后先完整读取成员，再生成SHA256并执行sha256sum -c；没有自哈希循环、不重复压缩、不覆盖旧归档。中断可能仅留下部分包，应结合最终状态和外层日志判断，不能仅凭文件存在认定成功。

回传时须同时提供 EXACT_SESSION 原目录、两个（或失败时已有的）tar.gz，以及所有并列状态/日志/.sha256文件，不能只发送汇总Markdown或只发送tar包。

## 本地验证

验证输出及退出码见 LOCAL_VALIDATION.txt。执行命令如下：

```bash
python3 tools/check_graph_ablation.py
bash -n docs/analysis/graph-ablation-revival/abba-preflight/run_two_abba.sh
python3 docs/analysis/graph-ablation-revival/abba-preflight/check_execution.py
git diff --check
git diff --quiet f98e6f4 -- . ":!docs/analysis/graph-ablation-revival"
```

原9项契约、bash -n、git diff --check通过。新增测试使用真实临时Git库验证HEAD/分支/已修改/staged/相抵staged/未知文件/导入环境，使用挂载替身验证NFS/真实路径/软链接/非NFS/空间/权限/缺失findmnt。Shell矩阵覆盖两候选INCONCLUSIVE正常结束、参数错误、无持久化目录、预检、契约、Python、tee、review、COMPLETE、tar、归档读取、SHA生成、SHA验证、已有包不覆盖、Git身份失败和SIGINT/SIGTERM。检查实际归档内容与哈希及失败后未启动下一候选；均属本地模拟，不证明服务器NFS或真实DCU通过。

## 服务器交接

执行前操作者必须确认独占、空闲DCU窗口；先在 /root/progen2-contest 做 status/branch/fetch/switch/pull --ff-only，再把完整HEAD与交付的最终SHA逐字符比较。检查本目录三个脚本已同步；运行器自己核对模型/Tokenizer、Torch2.4.1/HIP6.1.25065/gfx936、严格FP32/TunableOp、工作区和NFS。所有控制与候选使用同一HEAD。任何拉取/身份检查失败即停，不stash/reset/覆盖。

本轮没有官方Benchmark、four、Dispatch实现或统一候选晋级，也没有本轮DCU数值/性能结论。后续设备执行与独立审查必须使用新产生的确切目录。
