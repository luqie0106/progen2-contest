# 性能证据与待测项

当前固定容量 Attention 占完整 Decode 的时间比例：**未知**。
已有真实完整 Graph 验收没有 hipGraphLaunch profiler trace 或 SDPA 设备归因。
历史 C 路径 B4/P32/G512 完整生成均值4.673819秒，但不能从这个值反推 Attention 占比。
不能把旧 eager Attention 模块（含 QKV/out_proj）占比当作完整 Graph 的 SDPA 占比。

本轮尚无目标设备实测：capture 时间、峰值显存、完整生成耗时、Token 一致率均未测。
源码容量及有效长度见 DESIGN.md；拟议短/长档尚未 capture 或 replay。

## 第一阶段采集入口

`tools/audit_graph_kv_cost.py` 不修改模型实现或官方计时器。
先完整生成并核对公共字符串，失败立即退出；保存 full replay Trace 和设备 Event 时间。
另行测量27次 math SDPA 的独立 Graph，保留实际 KV 前缀 view stride，比较不同长度成本。
其与 full replay 的比例仅是组件成本估计，不是原 Graph 内准确归因；合成数据/独立调用不能证明真实时间占比。
检查 Trace 中实际设备 kernel 及其关联，无法归因时保留 unknown，不凭 kernel 名称猜测。
warmup_including_capture_s 包含预热与生成，不冒充 capture-only 时间。
该入口不提供分桶性能结论；不能把一次结果或短窗口 Trace 当作完整 Benchmark。

本地检查：语法编译及 --help；真实 HIP 运行待服务器执行。
代码通过 feat/graph-kv-bucketing 分支交付。在已配置好冻结 native 扩展及权重的服务器运行：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
# 从本轮审计分支创建独立 worktree：
git worktree add -b feat/graph-kv-bucketing-local ../graph-kv-bucketing origin/feat/graph-kv-bucketing
cd ../graph-kv-bucketing
git merge-base --is-ancestor 2a0b0bde8c0f9570660aabe53e23fba58cd7a425 HEAD
ls -lh tools/audit_graph_kv_cost.py full_step_graph/solution.py
python check_environment.py --full-hash
python -u tools/audit_graph_kv_cost.py --model-dir progen2/checkpoints/progen2-medium --tokenizer progen2/tokenizer.json --out results/graph-kv-phase1-run1
```

输出目录必须是本轮新目录，不覆盖旧记录。目标 gfx936 环境沿用冻结 native solutions，禁止计时期间构建。
需要回传 audit.json、完整日志和 full-replay-trace.json；不能只给截图或最优数字。

## 后续正式协议（仅第一阶段通过后执行）

先 Token 门槛，再 B4/P32/G512，最后 B1/P32/G256、B8/P32/G256、B4/P512/G64。
固定容量 A / 两档 B 使用独立进程 ABBA，再独立 BAAB；同权重、环境、预热次数及完整 generate 计时范围。
保存所有轮次、进程状态、源码哈希和输出；比较进程均值及配对方向、波动，禁止挑单次最好结果。
每轮保存各档容量、有效长度范围、Token 数、capture次数/单独耗时、切换次数、峰值 allocated/reserved、完整耗时及Token一致率。
冷 capture 与预热后正式计时分开报告，正式计时 capture 增量应为0；首次调用仍不得移出 generate 计时范围。
若任一数值/状态失败、收益被额外成本抵消、完整生成无稳定收益或显存成本不可接受，停止。
