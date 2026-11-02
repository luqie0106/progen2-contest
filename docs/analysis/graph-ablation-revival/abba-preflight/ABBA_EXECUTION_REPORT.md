# ABBA 执行状态（2026-11-02）

本轮真实 DCU 实验 NOT_RUN。实际执行 HEAD：NOT_VERIFIED；本机没有目标 DCU 或已连接的远程执行通道。没有新增 ABBA 数值、Graph、生命周期或性能结论，没有生成设备原始归档。不能将 50a15d6 的 screen 改称新版 ABBA。

审计接受 f98e6f4 作为未改变计算/协议的源码起点；本目录新增报告及编排属于后续可审计提交，正式执行前必须再次核对该提交的完整 SHA，所有 control/candidate 使用同一个 HEAD。原有全部推理/计时/判定文件不修改。

完整执行命令入口为 run_two_abba.sh；其参数要求完整期望 HEAD 和持久化 NFS 父目录。运行完成会显示 EXACT_SESSION，不自动读取旧结果。每轮保留 run/tee/review/completeness 的退出码、原始目录、日志、离线报告，归档和 SHA256 位于持久化父目录；归档失败保留部分文件并立即退出。数值/身份/证据失败绝不继续下一项。性能未通过不覆盖原检查器判定。

本地退出码：check_graph_ablation.py 九项 0；bash -n 0；git diff --check 0；外层替身成功路径 0、运行失败 1、复核失败 1、tar失败 1。替身不计算模型、不作为硬件证据。初始误操作和经授权完成的恢复详见 ABBA_INDEPENDENT_AUDIT.md。

服务器执行前须由操作者确认独占空闲窗口、绝对持久化目录及预期 SHA；本轮不运行 four 或官方 Benchmark，不集成/合并。源代码准备完成不等于已经服务器验收。

## 最终整改交接

后续执行器整改、身份/NFS规则、信号与失败路径以及归档内外边界以 FINAL_REMEDIATION.md 和当前脚本为准，替代上文旧版编排描述。本轮停止在 READY_FOR_DCU；最新提交与远端是否一致以交付消息记录为准。所有实际服务器数值及性能仍 NOT_VERIFIED。
