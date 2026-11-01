# Decode-only Phase 1 delivery

本交付仅实现 Phase 0/1。Phase 1 尚未通过，因此**没有安装候选**，Phase 2–6 未执行。
`mlp_native_decode_only` 是 manifest 中的冻结候选名，不是可加载 submission。
不要运行旧 `run_mlp_native.py` 代替本轮调查：它会重新搜索，并使用旧全 M 门槛。

## 冻结和基线

- 原实验 `d50eb49`，报告修订 `91f387a`；合并基点 `a66b748`。
- 只合并用户指定的原实验；没有 cherry-pick，没有变更 main/integration 分支。
- Plan 0/1 的完整配置写入每次运行 manifest；新计划固定使用 Plan 0 的 M=1/4/8。
- 原模型 MLP 顺序为 fc_in → act → fc_out；custom GELU 等其他模块未修改。
- 原 native 为 contiguous FP32 row-major 输入/权重，持久 handle，同当前 stream，输出先分配并复制 bias，alpha=beta=1；不作 dtype/layout 转换。
- 实际 decode 应以 block 的非空 `layer_past` 为上下文，再检查序列长度 1 和 M。不能靠 M 或序列长度单独判断。旧 capture 使用长度推断阶段，仅是历史标准两步捕获标签，不应复用为候选运行时路由。
- 同路径 bitwise 是本轮保守调查停止条件；跨实现容差仅诊断。完整生成必须通过项目 100% Token 要求。
- 本轮不修改 native 的 atomics 设置、算法或 tile。无逐次性能测量；Phase 1 原始比较日志不能当性能结果。

## 服务器

本地提交不等于已推送；只有确认远端已有本次提交后才执行 pull。当前交付**未推送**。
服务器须已有原归档，SHA256 为 `51cd4e8541a4cfa709383c23ddb248d840c72ffa7602d6c06a15d9956ec78071`。
调查会复制归档内张量并保存异常重放输入，需预留足够磁盘空间；不会覆盖旧目录。

```bash
cd /root/progen2-contest
git status
git branch --show-current
# 若工作区不干净，停止，不 stash/reset。远端分支可用后：
git fetch origin
git switch exp/mlp-native-decode-only
git pull --ff-only origin exp/mlp-native-decode-only
git rev-parse HEAD
ls -lh tools/mlp_decode_investigate.py tools/check_mlp_decode_investigate.py data/session-7css55by.all.tar.gz
python tools/check_mlp_decode_investigate.py
# 独占 DCU；先人工检查，存在其他测试任务则停止。
ps -eo pid,ppid,args
# 明确使用本轮新目录，不自动选择历史目录。
OUT="results/mlp-native-decode-only/phase1-$(date -u +%Y%m%dT%H%M%SZ)"
PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0 python tools/mlp_decode_investigate.py --out "$OUT"
# 离线读取本轮实际状态（脚本返回非零也请保留所有文件）
cat "$OUT/state.json"
cat "$OUT/REPORT.md"
ls -lh "$OUT"
```

若 Phase 1 BLOCKED，保留 comparisons.jsonl、repro.pt、environment.json、identity.json 和 error.json（若有），不要晋级性能。
若 Phase 1 PASS，也只表示当前同路径/容差检查通过：仍需独立审查日志与风险，然后实现实际候选及后续门控，不会自动执行后续阶段。
尚未运行 memory/race sanitizer；脚本不能据结果自动排除后端数据竞争。

## 最终分类约束

用户给定的五个最终结论仅适用于有对应测量的阶段。无 DCU 或调查未清除风险时不伪造 `NUMERICAL_FAILURE`/`MLP_GATE_FAILURE`，也绝不写 `PERFORMANCE_CANDIDATE`；记录 BLOCKED、最终分类 UNASSIGNED，待真实证据后确定。
