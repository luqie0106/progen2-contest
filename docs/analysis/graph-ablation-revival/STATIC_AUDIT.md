# 实现前静态审计表

审计日期：2026-11-02。此提交先于实验实现提交；工作区已有未提交草稿，未提交执行代码、未运行任何新 DCU 实验。此表区分源码可证明的调用路径、历史设备证据和本轮尚待验证项。**静态分析不能证明新候选的实际设备执行成功。**

## 冻结身份与现有证据

- fetch 后的当前 integration：`e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f`；实际入口 `full_step_graph/solution.py`，不是旧 `qk_joint_rope` 入口。
- 原功能分支 `feat/full-step-decode-graph@d5c8dcc`；合并前实测源码 `8eeab99b9ab9ba919e8bb9ece155f9de9e4dc266`，后续 integration 的推进入口提交未改变该运行时源码。见 `reports/full-step-integration/MERGE_DECISION.md`。
- integration 的合并后回归是 `WAIVED_BY_USER / NOT_RUN`，不能记 PASS。已验收的是冻结合并前源码及其真实组合。
- 原 Graph 四负载/Token/生命周期证据：`reports/full-step-graph/20261101-231834/`；本次 CPU 离线重新执行原 `review_full_step_graph.py` 得到 `PERFORMANCE_CANDIDATE`。无新硬件推理。
- 两轮合并前审查快照：`historical-sources/exp__full-step-graph-premerge__REVIEW.md`。报告记录公共门 27,648/27,648、正式测量 276,480/276,480；它是历史审核材料，不是本轮重新产生的设备输出。原包在 `exp/full-step-graph-premerge@d2d7748` 的 `reports/full-step-premerge/20261102/raw/`。
- Graph 证据是捕获对象、源码、replay 次数和真实设备 counter/position/KV 推进；没有 hipGraphLaunch API Trace，不将其描述为本轮 Kernel 级采集。
- 初始主工作区 `feat/mlp-block-dispatch@b526f9b` 干净；未切换或修改。新分支 `feat/graph-ablation-revival` 从上述 integration 新建，独立工作区 `/private/tmp/progen2-graph-ablation-revival`。

## 当前设备执行清单

`full_step_graph.Solution._capture → _step` 捕获整步；`generate → graph.replay()` 每个后续 Token 一次。每步覆盖 27 block、LM head、20 字母 greedy、输出写入、KV 写入、position/counter 更新。Prefill 由当前已安装模型的 `model.forward` 执行，仍在生成计时内。

| 特性 / 来源 | 状态 | 实际源码路径与被捕获调用 | 历史设备证据与边界 |
|---|---|---|---|
| Expanded RoPE / feat/rope-expanded-cache | ACTIVE | `full_step_graph/solution.py::__init__` 从 `rope_tables.fixed_pos_embedding` 取得 `self.sin/cos`；`rope_expanded/core.py::_get` 在设备构建并 repeat_interleave；`_step → self._rope → full_step_graph/kernel.py::_device_position_rotary → qk_joint_rope/kernel.py::_qk_joint_rotary_kernel → attention_rope_layout/kernel.py::_rotary_kernel` 按设备 position 读取表 | 原捕获路径的设备位置适配器 30 项位一致检查；不是独立 expanded 收益证据。表在构造阶段创建，不代表每步重新扩展 |
| Joint QK RoPE / feat/qk-joint-rope | ACTIVE | `_step → apply_joint_position`，grid 第二维 2，单 launch 的两个 uniform 区域分别执行 K/Q 原 rotary body；position 从设备标量读取 | 原 Graph 输出及设备位置检查通过；本轮未采集 launch 计数。不能凭开关继承判定关闭生效 |
| Grouped QKV / feat/qkv-grouped | ACTIVE | `qkv_fp32_optimized/core.py::install_grouped_full_head` 按 `group_perm` 重排真实权重行；`_step` 直接 `qkv_proj(x)` 后按 width 切 q,v,k，再 view heads；Decode 绕过 upstream mp_num=8 split | Eager 原组合报告逐负载约 8.02–8.94% 降时；不等于 Graph 中同样有收益 |
| Native MLP / feat/mlp-block-dispatch | ACTIVE | `_step → block._mlp_decode(x)`；`mlp_block_dispatch/core.py::bind_mlp(mode='C')` 闭包预绑定两个 `LinearPlan.forward`；`mlp_native_decode_only/core.py::ROUTES` 六个固定 solution。27 层共 54 plan；没有逐 Token Python phase/map 路由 | 合并决定记载 Eager 四负载降时 1.764/2.737/2.333/3.868%；Graph 保留 GEMM 与激活，但 Python 分派收益不能累加 |
| Custom GELU / feat/mlp-optimization | ACTIVE | `rope_fp32_fused_mlp/solution.py` 安装 `FusedNewGELU`；`bind_mlp` 把 act 对象捕获进闭包；`_step → _mlp_decode → act → mlp_fusion/triton_gelu.py` | 组合 Eager Token/性能历史在 `docs/analysis/rope-fp32-fused-mlp-NWt1UW/REPORT.md`；不能只改 mlp.act，旧闭包仍会用原激活 |
| Math SDPA / feat/attention-core | ACTIVE | `_step` 直接 `F.scaled_dot_product_attention`；`_capture` 在 `_math()` 中固定 SDPBackend.MATH，固定容量 mask 排除未来位置 | 已有完整 Token 通过；固定容量改变 softmax extent，不能据此声称全 logits 位一致 |
| KV / feat/kv-cache-opt 思路 | PARTIALLY_ACTIVE | 当前不是旧分支 installer；`_allocate` 分配 54 个静态 FP32 KV，`generate` 拷贝本次真实 Prefill KV，`_step` 设备 index_copy_；旧动态 KV 仍用于 Prefill | 静态 Decode 收益已包含；关闭静态 KV 会改变 Graph 地址/shape 前提，不能独立关成普通动态 cat |
| FP32 Linear/GEMM | ACTIVE | QKV/out_proj/lm_head 走现有 PyTorch Linear；仅 Decode fc_in/fc_out 走六项冻结 native solution；没有对所有 Linear 通用替换 | 尚无本轮实际 Kernel/solution Trace；原生默认路由的具体 Kernel 不能仅从 Linear 名称推断 |
| Residual / LayerNorm | ACTIVE | `_step` 的 `ln_1`、`ln_f` 是原生 LN；每层 `h = out + block._mlp_decode(x) + h`，Python 左结合两次 FP32 Add | 没有 Residual+LN 融合。双 Add 历史单调用 2→1 Kernel 是另一个实验的事实，不是当前新 Graph 下测量 |
| Tensor layout/copy | ACTIVE | Q/K RoPE 新连续输出、transpose；V view/transpose；KV index_copy_；Attention 输出 transpose/contiguous/view；Token index_copy_/input.copy_ | 退化 Decode shape 的 contiguous 可能仅返回 view；不能将源码 contiguous 数量当作实际设备 copy Kernel 数量。实际是否复制待目标设备证据 |
| torch.compile / 低精度 / FlashAttention | INACTIVE | 当前 full-step 调用链没有这些入口；严格 FP32，SDPA math | 分支存在不表示启用。低精度及 FP32 Flash 的数值阻塞仍保留 |

## 逐项关闭审计：精确修改边界与伴随变化

统一范围：**只评价 Decode 中该特性的边际价值**。所有组保留同一 Prefill 模型、相同真实输入、权重数值、mask、KV 布局、Graph 捕获算法、容量、预热、replay 次数、greedy、输出及计时边界。不能据此外推“全请求删除该优化”的收益。

| ID / 分类 | 关闭方法与唯一目标 | 预期设备变化 | 必须记录的伴随变化 / 可归因范围 | 数值风险与停止门 |
|---|---|---|---|---|
| A1 Expanded / REQUIRES_ADAPTER | Decode 从原表取偶数列得到 compact sin/cos；RoPE 表索引从 rotary 改为 rotary//2；仍保留单 launch joint QK 和相同 rotary 算术 | Decode 表容量/访问地址和整数索引改变；仍缓存表，不每步算 sin/cos | compact 是新设备位置适配器。原 expanded 表因 Prefill 继续保留；不是“完全关闭 RoPE cache”。Graph 捕获代码、Q/K 输出布局与 KV 不改；索引成本属于该表示方式的伴随成本 | 表值从已有设备 FP32 值选取，禁止重算三角函数；位置边界/宽度映射易错。要求 adapter Graph 位一致及完整 Token 门 |
| A2 Joint QK / REQUIRES_ADAPTER | K、Q 分别调用同一原 rotary body，各自设备 position wrapper；不再 joint launch | 每层一→两次 RoPE launch，输出存储和算术保持一致 | 设备 position adapter 是必需替代，不可改用 CPU item()。Graph 算法/缓存布局不改；Graph 内节点数变化是目标效果，不能同时改 head 拼接 | 禁 contraction/flush/reorder 参数保持；Graph adapter 位一致、完整 Token、生命周期 |
| A3 Native MLP / INDEPENDENTLY_REMOVABLE | 用已有 `bind_mlp(mode='B')`，闭包 fc_in/fc_out 改为原 ATen Linear；act/dropout 原对象不变 | 两项 GEMM 的 ATen/native 路由、内部 Kernel、分配/bias 实现可能变化 | 本候选评价整套 native MLP 路由；不把变化全解释为 Python dispatch。保留相同 `_mlp_decode` 调用结构、custom GELU 和其余算子。Graph 捕获与 KV 不改 | 默认 rocBLAS 与指定 solution 归约可能不同；原默认也观察过末位不稳定。公共 Token 必须 100%，失败不计时 |
| A4 Grouped QKV / REQUIRES_ADAPTER | constructor 对现有 grouped weight 应用逆排列；Decode 投影改用恢复的原 mp_num=8 行布局，再用 upstream 等价 split/reshape；Prefill 继续现路径 | QKV 输出行序和 head 重组改变，可能重新引入 copy；后续 Joint RoPE、Attention、MLP 均不替换 | 权重布局和 head 重组是一个不可拆的目标组合，不能把差异归为单一 split 指令。为保留 Prefill 需保留两套等值排列权重；**所有实验组都准备同样备用 QKV 权重**，约额外 729 MiB FP32，避免仅候选改变常驻容量。该研究对照因此有统一额外内存，不能直接当作原正式入口的绝对成绩。Graph 地址/节点自然不同，KV 布局不改 | 行逆排列错误、q/v/k 次序错误；不同 GEMM 行序可能改变默认算法/舍入。需验证权重排列映射与完整 Token。若显存容量不足，保留失败，不能换组内存政策 |
| A5 Custom GELU / INDEPENDENTLY_REMOVABLE | 只重绑 Decode 闭包 act 为已审核的 upstream NewGELUActivation，复用原 fc_in/fc_out bound native methods 和 dropout；不重建/重选 native plans | 一个融合 GELU Kernel 改为 upstream 多个 FP32 运算/临时张量 | 激活临时存储、Kernel 数和 Graph 节点数是目标变化；不同时关闭 native MLP。Prefill 保留 custom GELU。Graph 捕获算法、KV、其余模块不改 | pow/tanh 与融合实现可能有舍入/近似差异；表达式一致不是位一致。完整公共 Token 必须 100% |

**伴随变化处理原则：**改变目标算子的节点/临时存储是被测优化的组成部分；更改 Graph 捕获策略、KV 布局或其他算术模块则破坏单因素设计，必须停止该候选并单独报告，不计为该项成功消融。A4 的双布局常驻权重明确作为统一对照成本，不隐瞒其限制。

## 独立复活候选 R1：顺序双 Add（不属于五项消融）

来源 `feat/fp32-residual-layernorm@b56a5b12725e204a4efb24374ebbe45728d1badc` 的 `residual_add_experiment/kernel.py`，仅使用 `nan-right` 路径。**不融合 LN、不改变归约、不改变 Attention/MLP。**

| 当前路径 | 最小移植 | 预期变化 | 数值与混杂风险 | 当前证据等级 |
|---|---|---|---|---|
| 每层 `(out + mlp_result) + old_h` | 相同三输入，保留两次顺序 FP32 舍入及右 NaN 传播，输出新 Tensor | 两 Add Kernel → 一个候选 Kernel，消除中间 Tensor；Graph 可能消除历史 host 提交劣势 | 编译器重结合、NaN payload/sign、sNaN quiet、signed zero；不能只过 allclose。要保存目标编译产物，检查 data dependency，测试 adapter eager/graph 位模式和实际完整 Token；Graph 节点数变化是候选本身，LN/KV/捕获生命周期均不改 | 历史严格扩展数值与单个真实 B1 输入通过；Eager host 37.516→88.070us 退化，单次 Profiler Kernel 累计 7.20→2.08us。后者只是一对带采集观察，不能当稳定设备加速或本轮 Graph 收益 |

R1 必须对完整 control 独立比较，不在 A1–A5 任一关闭状态上叠加；单独目录、进程、原始样本、结果标签。历史性能失败在此仅支持重启问题，不支持晋级。

## 所有候选共同的先后门槛

1. 冻结源码/分支/工作区身份，编译与加载成功；捕获异常直接失败，不回退 eager、不重试。
2. 完整 Graph 捕获/回放、设备 counter/position/visible/KV 及无 reset A/B/A、跨 shape 生命周期通过。新 RoPE adapter 要求参考位模式相同；R1 另做顺序 Add 位模式与编译产物审查。
3. 同一候选完整四公共负载均与原固定参考 100% Token 一致，才能对该候选做任何性能测量。
4. 首轮仅 B1/P32/G256、B8/P32/G256；后续独立进程 ABBA；通过才可扩展四负载。所有原始样本保留，数值/捕获失败不计时。
5. 所有失败保留原始证据。测试后交付原始证据和独立复核报告，等待人工评审；**禁止自动合入 integration/main**。

本表没有声明任何新候选已通过设备门或有性能收益。
