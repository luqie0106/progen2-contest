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

## B1 真实 DCU 证据

执行提交 `d0da0c46371c07df901b5a05492116df4316dad4`。
结果包 `results/20261103T075833Z-exp-multi-token-verification-wr9ubh6g.tar`，
SHA-256 为 `b4b9cae9dc981693ce91e5ea8fc6bab30a53cbc2b2b66bff2bf54876f0332acf`。
退出码为 0。服务器与本地离线检查通过，四个执行源码哈希匹配该提交，
包内目录和文件权限均为 777。

真实 BW gfx936，Torch 2.4.1 / HIP 6.1.25065，FP32 highest、TF32 关闭。
K=4/8/16 均通过完整 B1/G256 Token 和 teacher-forced 逐位置 argmax 检查。

| K | 每轮接受候选 | 每轮推进 | 验证 Stream ms | 验证/单步成本 | 首筛完整秒 | 首筛降时 |
|---|---|---|---|---|---|---|
| 4 | 3.474 | 4.474 | 20.220 | 4.222× | 1.468097 | -19.285% |
| 8 | 6.083 | 7.083 | 20.120 | 4.201× | 1.026131 | 16.625% |
| 16 | 9.200 | 10.200 | 20.216 | 4.221× | 0.804186 | 34.659% |

每轮接受/推进包含无候选回退轮。验证成本来自独立事件诊断，原 Graph 单步
均值为 4.789 ms。仅有候选的轮次平均推进分别为 4.536、7.257、11.000，
对应 effective_speedup 为 1.074、1.728、2.606。此项为 Decode 估算。

K=16 的 A/C/C/A 完整秒数为 1.249001、0.498352、0.496758、1.247939。
两配对均正向，A 均值 1.248470 秒、C 均值 0.497555 秒，降时 60.147%，
加速 2.509×。首筛每档 K 均有一次约 0.3 秒的长迭代，交替复测未出现。
全部原始样本保留，长迭代原因尚待确认。

K=16 将 255 次原 Decode 调用减至 23 次验证和 2 次回退。
诊断中的候选查找共 0.768 ms、下载同步共 8.093 ms、CPU 管理提交共 2.852 ms。
当前主要耗时为约 20 ms 的完整验证执行路径。
上述为单会话 B1 开发测量。四负载结论保持 INCONCLUSIVE。

## B8 与四负载阶段

B1 已通过预设晋级门槛。`batched.py` 增加 B4/B8 独立行进度。
每行逻辑 KV 长度、RoPE offset、候选数和输出进度分别管理。
KV 使用额外 16 个物理 padding 槽，mask 同时限制行有效长度与因果位置。
试算区原地覆盖，commit 仅推进逻辑长度，完成行的 logits 被忽略。
批量 GEMM 使用矩形 padding，并在结果中记录有效输入占比与独立进度轨迹。
批量路径使用逐行索引的 FP32 RoPE，与单位置真实模型做严格 argmax 对照。

运行 `bash tools/run_multi_token_verification.sh --stage full`。
同一冻结 integration 下执行四负载、各 K 完整输出和 A/C 快筛，
增加混合 offset/候选数及非零废弃 KV 的逐位置检查、五次请求生命周期检查。
完整总降时至少 2% 时，对总时间最短的统一 K 执行四负载 A/C/C/A。
每负载两配对均正向才记为 PERFORMANCE_CANDIDATE，否则记为 NO_GAIN。
阶段失败保存 INCONCLUSIVE 并停止，以上门槛在执行前冻结。

B1 仅扩充输入无关预热，覆盖 offset=32/33 的形状组合，以验证长迭代是否
与 offset 特化有关。B1 验证和生成计算复用已测实现。
本地控制逻辑检查覆盖 4,366 个场景，含不同行进度、拒绝后覆盖、完成行和末尾截断。
B4/B8 数值正确性与四负载性能等待本阶段真实 DCU 结果。
