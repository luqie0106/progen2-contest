# B1 多 Token 验证实验

基点为 `origin/integration/fp32-optimized@73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`，
正式对照入口为 `submission/solution.py` → `long_kv_attention.solution.Solution`。
实验入口为本目录 `solution.py`，默认 K=4，可设置实例的 `candidate_k=8/16`。

## 已实现

- 当前请求 prompt 和已生成内容的 n-gram lookup，匹配长度 2–8。
  优先最长 n-gram、最长已观察续段，再按最近位置选择。
  同一个查找同时支持 prompt 重复和生成历史重复。
- B1、K=4/8/16，完整 27 层 FP32 批量验证。
- 验证输入为 `[pending,c1,...,cK]`，位置从当前逻辑 KV 长度开始。
  第 i 个 logits 预测第 i 个候选，末尾 logits 提供 bonus。
  首次不匹配时回填该位置真实 argmax，全部匹配时输出 bonus。
- 固定容量 KV。逻辑长度只推进 `accepted+1`，试算尾部由 mask 遮住。
  最后输出的 Token 保持 pending，下一轮才写入其 KV。
- 无候选时调用原 integration Graph。批量路径复用 joined 权重、Grouped QKV、
  通用联合 RoPE、Custom GELU，使用 FP32 Math SDPA 和通用 ATen fc_out。
  现有 Native MLP 和 fused attention 的单位置专用路径用于 Graph 回退。

规则依据为 `docs/SUBMISSION.md` 第 5 节和 `docs/INTERFACE.md` 第 4/5 节。
候选完全来自当前请求历史，外部参考仅由驱动在返回后比较。
生成固定数量的 20 种标准氨基酸，argmax 并列按既有 allowed_ids 顺序处理。

## 快筛

在项目根目录执行 `bash tools/run_multi_token_verification.sh`。
脚本会打印本轮 `RUN_DIR` 和可下载的 `EVIDENCE_TAR`。
成功与失败均保存日志、退出码和 JSON，权限为 777。
缓存位于本轮目录，证据包排除缓存。库的实际路径与 SHA 保存于 JSON。

快筛运行完整 B1/G256，分别预热 A 和 K=4/8/16。
完整 `generate` 的开始到返回及结束同步为计时区间，reset 在区间外。
对照直接调用当前 integration 的原 `generate` 方法，共用同一模型权重实例。
参考答案、Token 检查、事件解析和身份检查均在区间外。
计时调用自身包含候选查找、同步、状态管理、输出转换和已有 Graph 行为。

另执行逐位置 teacher-forced 检查和独立事件诊断。
Teacher-forced Token 取自当前 prompt，逐位置与原单步实现的 argmax 对比。
事件诊断记录验证/回退成本和 KV commit 区间，端到端收益取无事件插桩快筛。
KV staging 包含在验证耗时中。commit 事件区间包含主机等待和 stream 空闲，
JSON 同时记录下载同步墙钟和 CPU 管理提交墙钟，避免将区间误当作纯复制成本。

B1 首筛降时至少 2% 时自动运行 A/C/C/A 小规模复测。
两个配对均正向才形成 B1 信号。B8、四负载和最终候选判断需继续验收。
首筛不达门槛或复测失利则保存 NO_GAIN 并停止晋级。
2% 为本实验预先设定的快速晋级门槛。

离线检查使用 `python tools/run_multi_token_verification.py --check <本轮目录>`。

## 当前证据

本地依赖无 Torch/DCU。控制逻辑检查覆盖 2,581 个候选来源、接受与 KV commit
场景，并通过 Python/Bash 语法检查。尚无真实模型和 gfx936 结果。
当前结论为 INCONCLUSIVE。

B8 独立进度、四负载 Token 一致性和完整 A/C 性能待 B1 正向后实现与验证。
原型每轮下载预测并在 CPU 查找，相关成本计入真实完整生成时间。
