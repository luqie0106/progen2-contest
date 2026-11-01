# Attention out_proj FP32：P0/P1 采集交付

状态：**NEED MORE EVIDENCE**。没有 GPU 实测、候选实现、solution 搜索或候选 A/B；不能判 GO，也没有证据判 Default 最优或 NO-GO。

分支 `feat/attention-out-proj-fp32`，已 fetch 核验最新集成基点 `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`，feature 已 rebase 到该点。服务器必须先核验下方基点门；不能把未核验的运行称为最新 integration 实验。未修改任何已有模型、测试、benchmark 文件；只增加本目录。没有合并 integration/main。

## 源码边界

最新集成新增 `qk_joint_rope.solution.Solution` → `qkv_fp32_optimized.solution.Solution` → `attention_rope_layout` → `rope_fp32_fused_mlp` → `rope_fp32_fused` → `rope_sdpa`；`attention_core.core.install_sdpa` 替换实例 `_attn`；full-head/grouped QKV 的 AST 安装保留 upstream forward 的 merge/out_proj/dropout 段。

`progen2/models/progen/modeling_progen.py` 的 `ProGenAttention`：`out_proj = nn.Linear(embed_dim, embed_dim, bias=False)`。实际路径 `transformer.h.{0,13,26}.attn.out_proj`，输入 `[B,T,1536]`，输出同形。weight 预期 `[1536,1536]`、stride `[1536,1]`、FP32、cuda:0；bias **None**，没有 bias epilogue。device/stride 必须由采集的真实模块证实，不把预期当实测。与 MLP `fc_out` 的 `[1536,6144]` 权重及其历史 solution 无关。

`SDPA → _merge_heads → out_proj → resid_dropout`。Block 随后计算 MLP，再执行 `attn_output + feed_forward_hidden_states + residual`，不改变顺序、不提前 residual、不融合其他算子。

`_merge_heads` 四维分支 `permute(0,2,1,3).contiguous()` 后 `view`，五维分支 `permute(0,1,3,2,4).contiguous()`。它没有直接调用 reshape；contiguous 可能下发 clone/copy，也可能直接返回原 storage。返回 `[B,T,1536]` 连续不证明上游无 copy。

若 SDPA 返回标准连续 `[B,16,T,96]`，stride `[16*T*96,T*96,96,1]`，prefill 转置需要复制；T=1 时退化维使转置仍连续，通常共享 storage，返回 stride `[1536,1536,1]`。这只是条件分析。SDPA 具体输出布局依赖后端，只有真实 stride、storage、Profiler correlation 和设备活动共同证实后才允许写 NO ISSUE。不能用 CPU 合成布局代替 DCU SDPA 证据。

| 正式负载 | prefill T / M=B*T | decode T / M |
|---|---|---|
| B1/L32/G256 | 32 / 32 | 1 / 1 |
| B8/L32/G256 | 32 / 256 | 1 / 8 |
| B4/L32/G512 | 32 / 128 | 1 / 4 |
| B4/L512/G64 | 512 / 2048 | 1 / 4 |

采集真实生成的前两个调用（prefill + 首 decode），不是随机 GEMM。G 不改变每步 decode 的 M。本轮不代表后续 cache 长度/全部生成步的 layout 已验证。

脚本默认使用最新合入的 `qk_joint_rope` 入口（上游标记 PERFORMANCE_CANDIDATE，入口验收尚未完成），保留其既有数学与配置，不修改 QK/RoPE。可显式 `--submission qkv_fp32_optimized` 采集旧已验证对照，但两者数据必须分开，不能混称同一 Default。

## 本地验证

`cpu_layout.py` 从源码 AST 提取原始 `_merge_heads`，在明确标记的 CPU 合成连续输入上保存 shape/stride/storage 及 CPU Profiler 事件：`cpu_layout_evidence.json`。不是模型输出或 GPU 成本。语法编译、CLI help、diff whitespace 检查；尚未在目标 HIP 环境执行 probe。

## DCU 命令（Bash，在原 HIP Python 环境）

先确保该卡无其他实验；不安装依赖、不自动占卡搜索。仓库/权重/tokenizer 路径按服务器实际值修改。若尚未推送成功，需要先在可联网机器推送本分支或用交付 bundle 导入。

```bash
cd /root/progen2-contest
git fetch origin integration/fp32-optimized feat/attention-out-proj-fp32
git worktree add /root/attention-out-proj-fp32 origin/feat/attention-out-proj-fp32
cd /root/attention-out-proj-fp32
# 必须精确相等；不等即停止，先将实验重新建立在最新 integration 上，不能直接继续。
test "$(git rev-parse origin/integration/fp32-optimized)" = 6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56 || exit 1
test -z "$(git status --porcelain)" || exit 1
RUN=/root/attention-out-proj-results/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN"
python -c 'import torch; print(torch.__version__, torch.version.hip); print(torch.cuda.get_device_properties(0))' > "$RUN/environment.txt"
command -v rocblas-bench >> "$RUN/environment.txt" || true
command -v rocminfo >> "$RUN/environment.txt" || true
git rev-parse HEAD > "$RUN/commit.txt"
sha256sum /root/progen2-contest/progen2/checkpoints/progen2-medium/* > "$RUN/weights.sha256"
# 不设置 TF32 / 低精度 / TunableOp；若已有调优环境变量，先确认当前 Default 身份。
python attention_out_proj_fp32/probe.py \
  --model-dir /root/progen2-contest/progen2/checkpoints/progen2-medium \
  --tokenizer /root/progen2-contest/progen2/tokenizer.json \
  --output "$RUN/timing" --repeat 12 > "$RUN/timing.log" 2>&1
test $? -eq 0 || exit 1
# 独立 trace 进程；rocBLAS 日志有 host 扰动，此轮 timing 不进入性能判定。
ROCBLAS_LAYER=1 ROCBLAS_LOG_TRACE_PATH="$RUN/rocblas.trace" \
python attention_out_proj_fp32/probe.py \
  --model-dir /root/progen2-contest/progen2/checkpoints/progen2-medium \
  --tokenizer /root/progen2-contest/progen2/tokenizer.json \
  --output "$RUN/trace" --repeat 4 > "$RUN/trace.log" 2>&1
test $? -eq 0 || exit 1
tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")"
printf '%s\n' "$RUN.tar.gz"
```

两个进程都只有四负载各两次短生成/各两次采集，不运行正式 G256/G512 benchmark。第一次含编译/warmup；不把 profiler 全模型时间作为性能结论。保留 `real_tensor_*.pt` 原 storage/stride，包含权重，包可能较大。

## 证据解释和下一道门

`layouts.json` 记录 merge 前后真实布局、storage 指针/共享、weight/bias 身份。真实模型 Chrome trace 中 `outproj_probe::merge::*` 和 `outproj_probe::linear::*` 分开；isolated trace 中也分开标注。通过 CPU 父链及 correlation/External id 核对 clone/copy_、allocation、hipMemcpy、GPU kernel，不根据时间邻近猜归属。rocBLAS 日志与 isolated shape 对照：数学 GEMM M=B*T,N=1536,K=1536；column-major 日志可能交换 m/n，以实际 trans/lda/ldb/ldc 为准。若日志/Trace 没有 solution index，必须记录 unavailable，不能从 kernel 名猜 index。

`microbenchmark.json` 是 A/B 两组 **同一个 Default** 的逐次配对控制，merge 和 linear 分开。`host_call_us` 含 Python/ATen 调用及 submission，不能当纯 HIP enqueue；`synchronized_wall_us` 还含同步返回开销；`event_us` 是设备事件跨度，可能含 host 供给气泡，不能当纯 kernel 时间。GPU kernel 净时间以相关 trace 交叉核对。三种量不能相加。Profiler 的 CPU memory 也不等同于 GPU allocation；看设备 allocation/allocator reuse。

Default 重复数值记录 finite、按 int32 位模式计算 differing elements、max abs/rel；不设新容差。`default_short_tokens.json` 仅是当前 Default 的两个 token 与公开参考，**不是候选 A/B**，也不是完整 benchmark。没有采集候选 logits/token，因此不能宣称数值通过。

回传后先评估 out_proj GPU/host 预算和 Default/Default 噪声，再决定是否进入 solution enumeration。当前 **未枚举** solution，inventory 只有待采环境工具路径；不将 MLP fc_out 的 index 复制过来，不启动 TunableOp 自动搜索。P0 应先确认当前安装的 rocBLAS solution API 支持/ABI、支持的 FP32 shape/index 集合和 math flags，再制定明确候选数/秒数预算。未满足前置门就停止。

P1 使用保存的真实 input/weight/bias 做 native 小预算配对测量并逐位比较。若不 bitwise equal，完整记录误差，继续阻止性能验收，等待用户判断，不自行放宽阈值。P2 单独量 Python/C++ wrapper host 成本。P3 仅在数值通过后做低开销短窗口真实模型成对 A/B、logits 与 token 一致性；P4 才是原 benchmark。候选若只有 micro 收益而模型无净收益则 NO-GO；小于噪声或 CI 跨 0 是 NEED MORE EVIDENCE。现在这些数据均未产生。
