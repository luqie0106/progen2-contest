# 阶段基线：FP32 SDPA Math + RoPE Cache + Expanded sin/cos Cache

## 分支、范围与入口

- 分支：`exp/fp32-combined`，直接从 `feat/rope-expanded-cache` 创建。
- 继承代码提交：`4821cf58bd1db1268cc5835c1638b8716f2eb20a`。
- 此次阶段记录只新增本文和 `FP32_COMBINED_BASELINE.json`，不修改运行时代码。
- 生效入口沿用 `rope_expanded/solution.py::Solution`，没有新增别名或第二套实现。
- 已包含的三项：FP32 SDPA、输入无关的模型级 RoPE 表缓存、sin/cos 预展开及 offset view。
- 不合并 KV 优化、torch.compile、混合精度或 Flash 实验；不修改 main/队友分支，不运行服务器，不推送。

阶段配置必须显式固定为：

```bash
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
```

现有入口的缺省仍是 `sdpa-auto`；保留兼容性，不以默认 auto 代替本阶段 Math 配置。
旧的 auto/flash 后端选择项只是原 FP32 SDPA 的显式能力选择，不包含自研 FlashAttention
或 FP16/BF16 转换实现。本阶段不用 flash，也不修改这些旧诊断选项。

## 历史与排除检查

既有 `exp/rope-sdpa` 历史已经通过真实 merge
`dd16e31c13871a7c1d67d74623299e2129398191` 合并 SDPA。
`10f71a5` 添加组合入口，`4821cf58` 在此基础上接入 Expanded Cache。
本次所需特性均已在基点，不需再次 merge、复制实现或 cherry-pick。

确认 `c909ce6`（RoPE cache）和 `09aa63c`（FP32 Attention）是祖先。
以下不是基点祖先，当前跟踪树也没有对应实现：

| 排除特性 | 检查的分支/提交 | 结论 |
|---|---|---|
| 静态/预分配 KV | feat/kv-cache-opt `a97dc3e`、exp/kv-rope `e6fc960` | 未合入；仍是上游动态 cat |
| torch.compile | `bc17a49`、feat/torch-compile `2840b51` | 未合入；无 compiler installer |
| SDPA+compile | exp/sdpa-compile-mlp `3fd9146` | 未合入 |
| Attention FP16/BF16 | `1dd6235`、`c98b3aa` | 未合入；install_sdpa 无 precision 参数 |
| 其他 FP16/BF16 候选 | `3550d6f`、`e636a43` | 未合入 |

跟踪 Python 文件扫描未发现 `torch.compile`、`torch._dynamo`、`torch._inductor` 或
`PROGEN_ATTN_DTYPE`。`rope_expanded/core.py` 的低精度说明、测试中的 FP16/BF16
张量，以及原模型的 FP16 兼容注释不是混合精度优化，不删除必要的兼容性测试或上游源码。
已继承的 KV/Profiler 诊断也不等于安装静态 KV 算法，不为清理关键词删掉诊断。

`baseline/solution.py`、`progen2/models/progen/modeling_progen.py`、`public_test.py`、
`tools/benchmark_inference.py` 与本地 main 对应文件逐字一致。
未发现需剔除的无关优化代码，因此此次不做删除或重构。

## 组合审查：只有一套生效缓存和一次 SDPA 安装

实际构造调用链：

```text
rope_expanded.Solution
  -> rope_sdpa.Solution.__init__
     -> rope_cache.Solution.__init__
        -> baseline.Solution.__init__  [加载 FP32 权重，eval]
        -> self.install_tables        [动态选择 Expanded installer]
           -> install_rope_cache(table_type=ExpandedRopeTables)
              -> 一次建表，按维度/device/dtype参数共享
              -> 每层绑定私有 fixed_pos_embedding/apply_rotary_pos_emb
     -> install_sdpa                 [每个 Attention 绑定一次 _attn/forward]
```

`ExpandedRopeTables` 替换默认半宽表提供者，不是先实例化旧 `RopeTables` 再叠加新表。
半宽 sin/cos 只作为构建临时值，长期保存一对预展开表。相同参数的 Q/K 和层共享它们。
medium 为1个条目、393216 B，不是每层393216 B；旧入口 `rope_cache`/`rope_sdpa`
保留用于对照，但在新入口中不会再各创建一个独立 Solution。

SDPA wrapper 的 `_forward` 指向已绑定缓存的原 forward，只有一层 SDPA wrapper。
`install_sdpa` 自身不是任意次数调用都安全的幂等接口；当前公共构造只调用一次，
不因这一点额外改写安装框架。

运行时无 autocast、half/bfloat16 转换或 compile。SDPA core 明确检查 Q/K/V 为 FP32。
表构建的 `.to(device).float()` 与既有缓存/上游公式一致，保留原 FP32 表语义；
暖调用只做 slice/view，不引入每层表转换。旋转仍为
`(x*cos)+(stack((-odd,even)).flatten(-2)*sin)`，保持两次乘法和一次加法的顺序。
FP32 Math SDPA 与最初 baseline 自定义 Attention 的舍入路径本来就不同，不能要求两者
完整 logits 逐位相等来证明“组合没有新增变化”。本阶段比较基点代码，运行时文件未变。

缓存生命周期：模型实例拥有，reset保留输入无关表；miss/growth按原实现构建，增长保留旧前缀。
迁移后旧设备表需显式 clear 再预热释放/重建；不修改这项已记录策略。
KV仍由每次generate独立创建，保留原动态拼接和生命周期。

## 本轮本地检查（无服务器）

2026-10-30，macOS CPU，Torch 2.1.2：

| 检查 | 结果 |
|---|---|
| 27层模拟构造审查，使用真实安装器 | RoPE installer=1、SDPA installer=1、table build=1、共享条目=1 |
| 构造审查的参数/缓存/绑定 | state_dict不变；27层共享Expanded表；旧半宽缓存未被构造；无嵌套SDPA wrapper |
| medium独立表容量检查 | 393216 B |
| check_rope_expanded.py | 360组table/RoPE、42次Math forward、2282次torch.equal全部通过，max_abs/max_rel=0 |
| check_attention_core.py --backend math | 36次forward通过，KV严格一致；对上游最大输出误差3.87430191e-7 |
| check_rope_sdpa.py --backend math | 40次forward通过；SDPA/combined最大输出误差0 |

上述是本地 CPU/构造证据，不是本轮新增 DCU 验收；不运行完整服务器模型或 Benchmark。
构造审查脚本/结果与测试日志保存在本worktree忽略目录
`data/fp32-combined-baseline-audit/`，SHA记录在JSON中。可复核现有测试：

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_expanded.py
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_attention_core.py --backend math
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_sdpa.py --backend math
```

## 已有服务器证据及边界

详细结果来自主工作区已保存的
`data/rope-expanded-review-20261030/results.json` 和补充的 `supplied-patch-review.json`。
四负载生成token一致，6组Benchmark共120次计时均100%；两轮每负载10次均值相对旧
RoPE+SDPA的耗时下降为8.82%、7.91%、7.78%、8.37%。这是之前运行的观察值，不是本次
文档提交重新测得的成绩。完整logits并非逐位相等，对旧组合最大绝对误差3.12805176e-4。

原服务器有两个未提交 Attention 文件；用户后续提供diff，确认代码来自FP16实验扩展，
但两个RoPE入口未传precision，默认 `_dtype=None`，未启用低精度。该补丁默认路径本地
24次forward/216次严格比较通过。本分支直接保留基点干净FP32 core，不合入该补丁；
也不假定服务器已执行恢复命令。历史结果仍绑定当时服务器源码，不重标为新HEAD的测量。

较新 B8/L32/8 Token Trace（包含prefill）已测：

- 无RoPE细标注主对照：kernel与host launch均10225→9361，各减少864。
- 864=27层×Q/K两次×sin/cos两表×8次forward；已消除项不再计入下一阶段预算。
- 带RoPE标注：432个apply，RoPE kernel3456→2592，每apply由8降为6。
- 新版关联到RoPE的kernel为neg432、cat864、mul864、add432，无repeat copy。
- 新旧暖窗口均1次H2D、1次DtoH，没有新缓存额外H2D；不外推冷初始化/增长。

四个精确Trace目录与哈希保存在相邻JSON，原输入在主工作区data/data中，不要求复制到此worktree。

## 下一阶段 Attention decode 融合入口与候选

不在本阶段实现。下一实验应从本分支另外建 feat 分支，保持本阶段检查点稳定。
所有理论节省均需要新设备Trace及无Profiler测量，不用旧incoming bubble推算速度。

| 候选 | 函数入口 | 已测事实 | 理论kernel/launch目标 | 可减少的中间张量和限制 |
|---|---|---|---|---|
| 首选：单个Q或K的RoPE旋转/乘加融合 | rope_expanded/core.py::ExpandedRopeTables.apply_rotary_pos_emb | 新B8窗口每apply6 kernel，432次共2592；27层每forward54次apply | 若每apply用1 kernel：每forward324→54，减少270；一kernel一launch时host同量减少 | 负奇数切片、stack/flatten得到的旋转临时量、两个乘积临时量；保留输出和原表达式舍入，不融合SDPA或KV |
| 后续：Q/K联合RoPE | ProGenAttention.forward中取得sincos后、两次apply之前 | 两次apply共享表、offset和有效维度 | 若每层联合1 kernel：324→27，减少297；需验证真实launch数 | 同上，但必须支持Q/K各自stride、尾部未旋转维度和多种offset；改动范围比单apply大，先不做 |
| 后续：连同rotary/pass重组 | 同一forward的两次apply及随后的两次torch.cat | 旧B1/decode.0003源码辅助分组：rotation324+rejoin54=378 kernel | 若全head输出每Q/K各1 kernel，378→54，减少324；这是旧B1形状下的假设，不叠加上行收益 | 旋转半段和最终全head重组临时量；新版B8需另核对rejoin的实际kernel，不能把所有cat算进去 |
| 暂缓：QKV拆分/reshape复制 | ProGenAttention._split_heads及forward的Q/V/K拆分之后 | 旧B1/decode.0003每层3个copy，27层81个 | 只有下游原stride等价且无需搬运时才可能81→0；尚未证明 | Q/K/V布局临时副本；不能直接把reshape改view，需验证mp_num=8元素顺序和SDPA stride |
| 高数值风险，暂缓：FP32 core融合 | attention_core/core.py::install_sdpa内部core，绑定到module._attn | 旧B1/decode.0003为Q/K两次缩放mul+QK bmm+softmax+AV bmm，共5×27=135 kernel | 完全融合成每层1 kernel时理论135→27，减少108；不是已实现方案，也不实施FlashAttention | Q/K缩放副本、score/probability中间量；SDPA Math实际先缩放Q/K，不能擅自改成QK后缩放、在线softmax或更换归约顺序 |

旧B1依据：主工作区 `data/attention-decode-analysis/REPORT.md`、`next-candidates.csv`，
输入为pair.mpW1Vc的B1早期decode，采集提交31b0a45。较新B8依据：20261030T055632Z/
055658Z/055723Z/055749Z四份Trace，来源清单及SHA保存在JSON；两组窗口不混合汇总。

首选单apply融合也有数值风险：需要FP32分开的乘法/加法舍入，防止编译器FMA收缩或
fast-math改变结果；输入为非连续切片，必须处理真实stride及rotary_dim<head_dim。
先比展开表和局部输出torch.equal，再做相同历史logits/自由生成；这些是未来实验要求，
本次不新增融合、不运行服务器。KV静态化、compile、投影融合及混精均不纳入本阶段。

## 记录与复核

`FP32_COMBINED_BASELINE.json` 固定继承代码提交、运行时文件SHA、祖先/排除结果、
其他本地分支tip、本地测试结果及旧证据SHA。新增文档提交可通过 `git rev-parse HEAD` 获取。
后续检查实现未变：

```bash
git diff 4821cf58bd1db1268cc5835c1638b8716f2eb20a HEAD -- \
  baseline progen2 attention_core rope_cache rope_sdpa rope_expanded public_test.py tools/benchmark_inference.py
# 预期无输出
git diff --check
```
