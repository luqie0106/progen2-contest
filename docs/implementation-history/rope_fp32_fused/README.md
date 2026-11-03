# 独立 RoPE FP32 旋转融合实验

2026-10-30。分支 `feat/rope-fp32-fused` 从 `exp/fp32-combined`
的 `f881ea36bb6c9b1d68bfc25b0f15d6d970c89113` 创建。
已收到服务器环境盘点，并新增独立候选入口 `rope_fp32_fused`，不替换原入口。
新增 `FusedRopeTables`、单launch Triton Kernel、CPU语义模拟/服务器张量及编译产物检查。
服务器测试由用户执行并回传，本地离线复核；main、其他分支、已有 baseline 文档和已有运行时代码均未修改。
本轮结果见 [RESULTS.md](RESULTS.md) 与 [results.json](results.json)；复现步骤见 [SERVER_VALIDATION.md](SERVER_VALIDATION.md)。

## 当前候选与验证状态

- `FusedRopeTables` 继承 Expanded 表构建/缓存，仅覆盖旋转 apply；构造期沿原 installer
  使用 table_type 绑定。Solution 仅换安装器和metadata，generate/reset/SDPA实现继承不变。
- 输入、两张表和输出均FP32；必须HIP cuda设备，支持非负stride及view storage_offset；
  非FP32、CPU、autograd等不受支持输入显式报错，无自动fallback。
- 一个输出元素读取原值及相邻列、选取原奇列负号，然后两次FP32 mul和一次add。
  输出连续，不额外加storage_offset，sin/cos各自使用独立stride。
- 固定BLOCK256、num_warps4、num_stages1，无autotune；显式
  enable_fp_fusion=False / allow_flush_denorm=False / reorder_instr=0。
  OFFSET为运行时标量，避免每个decode位置都产生constexpr specialization。
- CPU测试执行真实Kernel函数体的AST并模拟load/store，不依赖Triton，不是产品CPU fallback。
  局部41组、18次真实小Attention结构中的模拟forward通过：位模式一致，
  max_abs/max_rel=0，signed-zero mismatch=0。另检查单次host调用和配置、实例绑定，
  以及产物门槛对FMA/relaxed flags/缺失机器码的拒绝。
- 服务器环境JSON已保存在 `environment-evidence.json`：Torch2.4.1/HIP6.1.25065、
  BW gfx936、厂商Triton3.0.0，hipcc=/opt/dtk/bin/hipcc；后端源码明确接受上述选项。
  这是实现前的环境盘点快照，后续真实测试见RESULTS.md。
- 用户完成DCU张量/产物、完整生成、两轮Benchmark和六组Trace：41组局部位模式一致，
  完整Token一致率100%，计时总和下降2.1529%，每apply实际Kernel6→1。
  完整logits不逐位相等；模块归属仍partial，不宣称完整关键路径归因。

## 负号路径修复：bitcast + XOR

用户回传的gfx936首例 bitwise_equal=true/max_abs=0，但静态门槛仅
llvm_sub_absent=false：LLVM为 `fsub float 0.000000e+00, %33`，机器码为
`v_sub_f32_e32` 后接cndmask。两次mul与一次add保留、未见FMA。
此为用户回传的首例结果，不是41组全部通过。

本修复将partner bitcast为uint32，整数选择偶数列的0x80000000/奇数列的0作为掩码，
XOR后bitcast回FP32。负号与选择均在整数域表达，保留+0/-0符号位；
`x*cos`、`rotated*sin`、最终加法和三项禁用选项均未更改。
编译器仍可能改写表达式，必须以新LLVM/AMDGPU产物和位模式测试验收；产物不符即停。
继续拒绝fsub/FMA/MAD/relaxed flags，新增拒绝机器码v_sub*_f32，包括e32/e64后缀。

41组数量保持不变：消去误差case扩成四对相反符号输入，四个边界case各包含16种
有限值的全部256对（含+0/-0、最小/次小/最大次正规、最小正规等）。
另直接执行源码负号路径32条lane检查，确认中间量的零符号，且能识别0-partner的错误；
不宣称NaN payload覆盖。此修复的本地验证见local-checks.json；没有执行服务器。

## 原实现逐项审查

审查全部 `rope_expanded/core.py`，以及 `rope_cache/core.py` 的实例绑定、
`rope_expanded/solution.py` → `rope_sdpa/solution.py` 的安装顺序，
模型 `ProGenAttention.forward/_split_heads`、原始旋转函数。
Expanded tables 先安装，再由原 SDPA 包装；通过新的 table_type 替换 apply，
不改 Attention Core、KV、MLP、Linear 或精度配置。

- 输入为 permute 前的 `[B,S,H,R]` Q/K 前段。medium：hidden=1536，H=16，
  head_dim=96，rotary_dim=48，27 层，mp_num=8，参数和旋转输入 FP32。
- QKV 按 query/value/key 顺序 split，Q/K 分别 `_split_heads`，再截前 R 列。
  CPU 按实际 reshape 路径复核，四负载 prefill 的旋转输入 stride 为
  `(S*1536,1536,96,1)`，storage_offset=0，不连续；reshape 已发生复制。
  decode S=1 同公式。此为 CPU 实测布局，不能代替 DCU 捕获；融合须接收真实 stride，
  不能硬编码上述布局，也不能顺带删除 QKV 复制。
- `rotary_dim=None` 时旋转整个 head；显式 rotary_dim 时只旋转前段，之后原 forward
  将旋转结果与未旋转后段 cat。有效维度须正偶数且不大于 head_dim。
- K 先调用 apply，Q 后调用，共用 sincos/offset，每层每 forward 两次。
  prefill offset=0；decode/chunk offset=past_key.shape[-2]，查询表长 offset+S。
  position offset 与 tensor.storage_offset 是不同概念；Kernel 参数指针已指向 view
  的首元素时不能重复加 storage_offset，partner 取列 `d xor 1`。
- sin/cos 是 FP32 `[L,R]`，连续 stride `(R,1)`；缓存按维度、device、输入 dtype、
  默认 dtype 区分。正常初始化容量1024；增长保留既有前缀。
  apply 的两个广播 view 为 `[1,S,1,R]`，按 offset 选择行，batch/head 广播。
  保留原表构建、增长和生命周期，不在新 Kernel 中重算三角函数。
- Q/K 与表在相同设备；服务器用 HIP 的 `cuda:0`。旧实现局部低精度输入会与 FP32 表
  类型提升；本实验仅 FP32，未来新入口对非 FP32 应显式拒绝，不静默降级。
- apply 先建表 view，取 x1=偶列、x2=奇列，计算 `-x2`，
  `stack((-x2,x1),-1).flatten(-2)` 得 rotated，接着 `a=x*cos`，
  `b=rotated*sin`，最后 `a+b`。两次乘法均先舍入到 FP32，再相加舍入。
  负号不是把最终表达式改成减法的许可；signed zero、次正规数也需验证。
- 新 Kernel 可直接读取每对原值、表值并写连续 `[B,S,H,R]` 输出，消除负号/stack/
  两个乘积临时量；保留后段 cat、permute、KV cat 与 SDPA。
  不合并 Q/K 两次调用、不扩大到 head 重组。必须检查输出布局对后续行为的影响。

## 现有 Trace 的六个 Kernel，逐条关联

输入：`data/data/20261030T055749Z-feat-rope-expanded-cache-7n_xhryb/`
`load2_b8_l32_g256.trace.json`，SHA256：
`8ef31b8f9ac4db5d12694e12cb1956113c87d738ceaab197d6d5bf53cddcc37e`。
本次重新解析原 Trace：只取 CPU user_annotation `rope.apply`，共432个。
设备只取 `cat=kernel`；设备 correlation → 唯一 runtime → External id →
唯一 CPU op，核对 runtime 在同线程 CPU op 内，再按同线程 CPU 范围归入 apply。
不用 GPU 时间推断功能，不计同名 gpu_user_annotation。
432个 apply 各6个 Kernel，共2592个。

| 来源 | 每 apply Kernel | 全窗口次数 | 累计设备 Duration us |
|---|---:|---:|---:|
| `aten::neg`，奇列取反 | 1 | 432 | 1700.639 |
| `aten::stack` 内的一个 `aten::cat`，两个输入各一次 direct_copy | 2 | 864 | 3224.157 |
| `x*cos` 和 `rotated*sin` | 2 | 864 | 3755.355 |
| 两乘积 `aten::add` | 1 | 432 | 918.558 |

第一个 apply 的设备 correlation / CPU External id：
neg 143/145；两次 cat 154/151、162/151；mul 174/160、184/161；add 194/162。
两次 cat 关联到**同一个** CPU cat 151，父范围是 stack 146；flatten/view 无 Kernel。
所以六个来源均可由单次元素映射表达，不是基于总数量猜测。
本范围里的 cat 不包含 RoPE 后段重组或 KV cat。

理论单 apply 6→1，单 forward 324→54，8 token 窗口2592→432，少2160个
Kernel；host launch 是否同步减少必须重新独立统计。上述设备累计时长约9.599 ms，
不代表设备墙钟或可回收时间。当前 Trace 自报 Torch2.4.1/HIP6.1.25065/BW，
采集提交4821cf58，工作区有 attention_core 两文件改动；不是新分支的干净验收。
不把历史窗口或历史完整 token 结果冒充融合实现结果。

## 环境证据与硬件验收边界

本机 macOS ARM64，Torch2.1.2，HIP=None，cuda_available=False，无 Triton、hipcc。
本机不能编译或执行目标 Kernel，也不能自行生成目标机器码；后续只离线审查用户回传的产物。

但不是“服务器不支持 Triton”：历史本地记录
`data/data/torch-compile.compile-mlp.default.auto.q0LY3I/primitive.json`
为 passed，设备 BW，gfx936:sramecc+:xnack-，Torch2.4.1/HIP6.1.25065。
同目录真实 cache/triton 中有 ttir/ttgir/llir/amdgcn/hsaco，
cache/inductor 代码使用 `import triton.language as tl` 和 `@triton.jit`。
一个历史 triton_.json 的 target 为 hip/gfx936/warp_size64，
包含 `enable_fp_fusion: true`、`allow_flush_denorm: false`、`reorder_instr: 1`。
这证明历史厂商栈有 Triton 路径，不证明当前 pip 上游版本可替换它，
也不证明该厂商版本能对本算子可靠禁用 FMA。不能直接移用 CUDA PTX inline asm。

本次环境JSON补齐了当前厂商后端及选项，故实现独立Triton候选；能否编译并保持舍入仍需手动执行。
HIP C++ extension 只有在实际 hipcc/headers、架构、PyTorch ABI、stream 和编译验证
齐全后才是另一条候选，不默认标准 ROCm 工具链适配 gfx936。
不安装/升级/替换服务器 Torch、Triton、驱动，不为通过测试启用 fast-math。

## 环境盘点交接（现已收到JSON；保留复核步骤）

先只收集信息，回传完整 JSON 和终端输出。此脚本不编译、不运行模型、不分配计算张量；
读取设备属性可能初始化运行时，不等于完全无驱动调用。缺项在 errors 中明确记录。
报告正常写出不等于环境通过。使用服务器原来运行 Benchmark 的同一个 Python 环境。
不要运行服务器 Benchmark、完整生成或安装包来完成这一阶段。

以下由用户/另一个 agent 在服务器手动执行，本 agent 未执行。
分支同步前先确认工作区状态；拉取失败停止处理，不 reset/stash/强制覆盖。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-fp32-fused
git pull --ff-only origin feat/rope-fp32-fused
git status
git rev-parse HEAD
ls -lh tools/probe_rope_fusion_environment.py rope_fp32_fused/README.md
mkdir -p data/rope-fp32-fused-env
ROPE_ENV_DIR=$(mktemp -d "$PWD/data/rope-fp32-fused-env/probe.XXXXXX")
python tools/probe_rope_fusion_environment.py --output "$ROPE_ENV_DIR/environment.json"
# 离线 JSON 语法检查；不是设备或编译验收
python -m json.tool "$ROPE_ENV_DIR/environment.json" > /dev/null
printf '%s\n' "$ROPE_ENV_DIR/environment.json"
```

请回传：

1. 上述 JSON（含 Torch/HIP、设备架构、Triton 版本/路径、HIPOptions 全部字段、
   parse_options 源码/哈希、hipcc 路径）及 git 状态/提交号。
2. 若 HIPOptions 导入失败，保留错误，由检查 agent 找到当前厂商包对应 backend 的
   options/parse_options 实现；不要换 pip 上游版本修复。确认是否接受
   `enable_fp_fusion=False`、是否有独立 fast-math/denorm/reorder 选项及其实际语义。
3. 后续需要显式手动编译一个独立最小 FP32 元素算子并执行、同步，保存原始报错或成功
   输出和编译产物，确认目标 gfx936/current stream 能运行。这一步须在看到环境后
   按实际 API 编写，不以 import 成功代替。现由 check_rope_fp32_fused.py 提供独立小张量编译/执行与产物保存；尚未在服务器执行。
4. 随后的旋转候选必须保存 TTIR/LLVM IR/机器码：两条 FP32 mul 再 add、无相应 FMA/
   MAD 收缩、无把负号变为其他舍入路径的重排；核对次正规数设置，辅以能区分 FMA
   与分开舍入的输入及 signed-zero/极值/随机张量测试。只设置一个 flag 不算验证完成。

## 环境确认后的数值与性能验收约定

仍使用 `PROGEN_ATTENTION_BACKEND=sdpa-math`、`PROGEN_QKV_LAYOUT=native`。
当前候选入口为 rope_fp32_fused，具体可执行步骤见 SERVER_VALIDATION.md；下述为验收口径。

- 先 CPU 静态与索引测试（真实 stride、非零 storage_offset、offset、部分/全旋转、
  B1/B8、prefill/decode/chunk），再 DCU 局部 Q/K：逐位相等、绝对/相对误差、dtype/
  device、signed zero 分开报告；相对分母为 max(abs(reference),1e-12)。不改阈值掩盖失败。
- 用同一输入张量验证原表达式与候选；完整模型还需旧版自比较、共享历史 logits 和
  自由完整生成，记录每样本首分歧。四负载每次所有 token 与原 exp/fp32-combined
  入口 `rope_expanded` 以及公开 FP32 参考比较，不能只报告平均一致率。
- 无 Profiler：原 benchmark 脚本四负载，warmup=3/repeat=5 两轮，第二轮反转版本
  顺序；同权重、设备、环境/精度/后端/布局，同基点源码哈希。逐次时间、mean/stdev、
  min/max、总耗时、一致率均保存；不挑最优值。候选分支中的未改 `rope_expanded`
  可作为同源码基线，并核对其与f881ea36的SHA，避免反复切分支污染环境。
- Profiler：同配置 B8/8 token 主对照及独立 rope.apply 标注对照，记录真实 Kernel 数、
  host launch 数和 API 时间、CPU范围时间、设备 Duration/区间并集、gap/覆盖率；
  检查 RoPE 缩减后热点是否转移。逐条关联，不用 ATen 次数代替 Kernel。
  不从短窗口/带标注数据推出完整 Benchmark 收益。
- 每次采用本轮确切输出目录；原始 CSV/JSON/Trace/源码及环境哈希保留，离线检查。
  不修改已有采集框架、归属算法、计时或一致率规则。

## 本地检查记录与后续服务器结果

`/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_expanded.py` 通过：
360组 table/RoPE、42次 FP32 Math forward、2282次严格比较，max_abs=0、max_rel=0。
这些是未改原实现的 CPU 回归，不是融合 Kernel 验收。
环境收集脚本在本机输出有效 JSON，明确记录缺少 Triton/HIP/DCU。

融合CPU源码体模拟tensor误差为0。后续用户完成真实DCU测试，设备局部tensor误差也为0，
完整Token一致率100%，两轮性能和Trace结果已汇总到RESULTS.md。
完整logits逐位等价、完整设备模块归属和精确关键路径仍未证明；保留partial证据边界。
