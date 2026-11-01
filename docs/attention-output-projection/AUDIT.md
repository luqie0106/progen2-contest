# Attention 输出投影与布局：第一阶段只读审计

日期：2026-11-01。分支：feat/attention-output-projection。
本轮仅新增审计文档和从历史 audit.json 摘录的 Kernel 清单；未运行 GPU、编译候选或修改运行时代码。

## 基点与证据身份

新分支从本地 origin/integration/fp32-optimized@6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56 建立；本轮没有 fetch，不能称为远端最新。
历史 Trace 运行提交 a3defa5412172da20d87212f4174069a2ee0965d，入口 qk_joint_rope，Torch 2.4.1 / HIP 6.1.25065 / gfx936 / FP32。
证据位于同仓库旧工作区 attention-out-proj-worktree/attention_out_proj_fp32/evidence/IUOXOjWi/：audit.json、REPORT.md、原始 raw-evidence-without-real-tensors.tar.gz。
完整 capture 位于 C:/Users/wl/Desktop/运行结果/capture.IUOXOjWi.tar.gz；既有审核记录 SHA256 为 6b2feb11f8e254cb2590f231cb2a643dca9e10be99f3affd987d40e8ad766c65，本轮未重新解包重算原始 Trace。
本轮读取了源码、既有审核及 audit.json，kernel_inventory.json 是其派生摘录，不是新增采集或独立重新归属。
用户给出的 B1/B8 out_proj 4.575/9.444 ms 是含 Prefill 的短窗口累计活动量；本轮未定位这两个汇总值的原始文件，不将其与隔离 Trace 拼接为端到端预算。

## 源码路径

progen2/models/progen/modeling_progen.py:86 定义无 Bias out_proj；:96 的 _merge_heads 对四维张量 permute(0,2,1,3).contiguous()，再 view。
:213–216 顺序为 merge → out_proj → resid_dropout；:274–275 在 MLP 后执行 attn_output + feed_forward_hidden_states + residual。
qk_joint_rope/solution.py 继承 qkv_fp32_optimized；attention_rope_layout/core.py 的 AST 修改保留输出投影尾段。attention_core/core.py 安装 SDPA 的 _attn，native layout 无额外强制 Q/K/V contiguous。
本轮没有改变上述路径、MLP dispatch、QKV/RoPE、残差顺序或公开测试。

## 实测 Shape 与 Stride

历史采样层为 transformer.h.{0,13,26}.attn，覆盖 Prefill 和首 Decode。weight shape [1536,1536]，stride [1536,1]，连续 FP32，bias=None。
Linear 输入和输出 shape [B,T,1536]；数学 GEMM M=B*T、N=K=1536。下表 stride 为输入布局记录，不将预期输出 stride 冒充实测。

|负载|阶段|SDPA 输出 shape|SDPA 输出 stride|Linear 输入 stride|M|
|---|---|---|---|---|---:|
|B1/L32|Prefill|[1,16,32,96]|[49152,3072,96,1]|[49152,1536,1]|32|
|B8/L32|Prefill|[8,16,32,96]|[49152,3072,96,1]|[49152,1536,1]|256|
|B4/L32|Prefill|[4,16,32,96]|[49152,3072,96,1]|[49152,1536,1]|128|
|B4/L512|Prefill|[4,16,512,96]|[786432,49152,96,1]|[786432,1536,1]|2048|
|B1/L32|Decode|[1,16,1,96]|[1536,96,96,1]|[1536,1536,1]|1|
|B8/L32|Decode|[8,16,1,96]|[1536,96,96,1]|[1536,1536,1]|8|
|B4/L32或L512|Decode|[4,16,1,96]|[1536,96,96,1]|[1536,1536,1]|4|

12 组 Prefill merge 均不同 storage，存在 contiguous/clone/copy_ 及 direct-copy device Kernel；12 组 Decode 均共享 storage，无 merge Kernel、clone/copy_ 或正向 allocator 事件。24 组 out_proj scope 无隐式 clone/copy_；转置权重为视图。

## Kernel 类型与可消除操作

|对象|已观察实现|潜在研究目标与限制|
|---|---|---|
|Decode M=1/4|Cijk_S + MT32x16x16、GSU4，两 Kernel|原生固定形状 FP32 GEMV 可研究是否避免额外初始化/多 Kernel 路径；Cijk_S 具体职责需源码或指令证据，不能直接判定可删|
|Decode M=8|MT32x16x32、GSU1，单 Kernel|小 M 调度/权重复用；没有现成的第二个 launch 可消除|
|Prefill merge|ATen direct_copy elementwise Kernel|可研究投影直接读取上游 stride 或让上游产出可直接投影的布局；这是候选假设，未证明兼容和净收益|
|Decode merge|permute/as_strided/view 的 CPU 元数据操作|本窗口无设备复制可删；仅列入 Host 调度只读调查|
|Linear 输出|输出 allocator 事件 + GEMM|不能把 allocator 事件当 hipMalloc，也不能推断存在可移除 workspace|
|Bias/残差 epilogue|out_proj 无 Bias，残差在 MLP 后|没有独立 Bias add 可融合；不得把 residual 提前到 out_proj|

完整符号和既有 correlation/CPU op 在 kernel_inventory.json；归属沿用原审核的唯一 runtime launch 与 CPU scope 包含关系，不按名称或时间邻近猜测。
历史孤立 Decode Linear Kernel 总计 M1 约20.64–21.92 μs，M4 约22.72–24.16 μs，M8 约29.44–32 μs。真实模型 Prefill copy 约4–44 μs。这些都是带 Profiler 的窗口观察，不能乘27层/生成步数推算稳定端到端收益。
Decode merge event 仍约35 μs但零设备 Kernel，说明 event 跨度包含 Host 供给气泡；Host、event、kernel duration 不能相加。

## 优先级与阶段门

1. 优先：Attention 输出投影 + 布局；联合研究原生 FP32 Decode GEMV，固定 N=K=1536、M=1/4/8，Prefill 布局问题单独记录。
2. Host 调度微优化：本轮只读。既有受保护 Python 路由在 M8 平均慢2.789 μs/次，说明 wrapper 成本必须独立测量，不能直接复用旧路由作为优化。
3. hipBLASLt fused epilogue：仅兼容性调查。既有能力包记录 hipBLASLt 0.6 库路径，但未证明目标设备、全 FP32、具体 epilogue、stride、workspace、ABI 或 PyTorch stream 兼容。源码无 Bias 且残差顺序受限，本轮无已证实可融合 epilogue。未查询网络或将新版上游能力套用到本机版本。

第二阶段才做固定形状 FP32 小实验，本轮到此停止。应先固定候选数、数值门及时间预算；保持 FP32，不套用量化 MMQ，不修改 MLP dispatch 或集成入口。
历史 M1/4 Default 自身存在逐位漂移；旧8候选未通过严格门，M8虽通过但无新 Kernel 收益。这不证明全局最优，也不授权放宽数值标准。
新的原生 GEMV 要独立证明正确性，再隔离 Kernel 与 Host 成本；只有前置门通过后才考虑模型 A/B。未证明 B1 可从约5.89秒降到5.8秒以下。
