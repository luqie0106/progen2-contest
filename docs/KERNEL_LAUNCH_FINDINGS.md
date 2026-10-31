# Kernel Launch 对速度的影响：已有 Trace 离线分析（2026-10-30）

## 结论

现有数据支持主机逐算子提交路径是重要优化方向，但不支持把主要时间全归给
`hipLaunchKernel` / `hipExtModuleLaunchKernel` API 本体。应区分：

1. Launch API 内部的主线程范围墙钟。
2. 两次提交之间的 ATen/native 包装、张量操作和未标记工作。
3. 设备 Kernel 本身及依赖/同步。

本轮只离线读取已有 8 份 Trace，没有运行模型、重测四负载或修改 MLP。
MLP 原生融合由队友负责；旧 `torch.compile` 结果不能用于否定不同实现的原生融合。

## 已有实验覆盖与证据来源

四负载 Benchmark 已有同提交 `57457d7` 的两轮，每轮每负载 5 次；两版共 80 次正式生成，
结果均字符一致。优化版各负载耗时下降范围为 13.3%–15.3%，无需为此重复 Benchmark。

本轮使用的 Trace 均在下载后的本地 `data/data/` 下：

| 用途 | 原始目录 | 提交 / 窗口 |
|---|---|---|
| B1 Baseline / RoPE+SDPA | `pair.mpW1Vc/{baseline,rope_sdpa}/load1_b1_l32_g256/` | `31b0a45` / 8 Token，显式 Prefill/Decode |
| B8 Baseline / RoPE+SDPA | `20261029T094230Z-exp-rope-sdpa-h_3vosrq/{short-baseline,short-combined}/` | `57457d7` / 8 Token，无显式阶段标记 |
| B1 原始 / Compile MLP | `20261029T072629Z-exp-sdpa-compile-mlp-bj2wm28n/{baseline-load1_b1_l32_g256,compile-load1_b1_l32_g256}/` | `3fd9146` / 8 Token |
| B8 原始 / Compile MLP | `20261029T073147Z-exp-sdpa-compile-mlp-9e4mzuzs/{baseline-load2_b8_l32_g256,compile-load2_b8_l32_g256}/` | `3fd9146` / 8 Token |

每对只在自身配置内比较，不将不同提交/窗口拼成一个性能对照。
B8 模块来源为 `20261029T104116Z-exp-rope-sdpa-ult2dwqy`，16 Token，仅作实际模块角色与
调用次数证据，不能直接与 8 Token 时长比较。B8 旧短 Trace 没有可靠阶段标记，不补猜阶段。

## Launch API 本体与提交间隔

下表来自带 Profiler 的 Trace；API 总墙钟不是正常推理的可节省 CPU 时间，
也不与设备执行时长相加。平均值为实际观测 API 总墙钟 / 调用数。

| 窗口 | 版本 | Launch API 次数 | API 总墙钟 ms | API 平均 μs |
|---|---|---:|---:|---:|
| B1 | Baseline | 10,218 | 49.695 | 4.863 |
| B1 | RoPE+SDPA | 9,948 | 48.213 | 4.847 |
| B8 | Baseline | 10,495 | 48.717 | 4.642 |
| B8 | RoPE+SDPA | 10,225 | 49.610 | 4.852 |

主线程相邻 Launch 的间隔定义为“前一次 API 返回 → 下一次 API 开始”，
包含期间的其他工作，不是设备 Kernel 间隙或纯调度等待：

| 窗口 | Baseline 中位数 μs | RoPE+SDPA 中位数 μs |
|---|---:|---:|
| B1 | 26.450 | 25.170 |
| B8 | 26.151 | 25.416 |

B8 优化版 API 总墙钟反而略增，说明其端到端收益不能主要解释为 API 本体更快。
间隔中位数明显长于单次 API 平均值是调查提交前工作的重要线索；两个统计不能简单相乘
求总收益，也不能只凭它们宣布 CPU 因果。

## 设备空档究竟与哪些主线程范围重叠

在同一 Trace 时钟上，将所有已捕获 kernel/memcpy/memset 区间按单设备求并集，
再把没有设备活动的区间与主线程范围取交集。主线程优先级为：
Launch API > 同步/阻塞复制 API > 其他 runtime > ATen > 未标记。
五类互斥，API 嵌在 ATen 中也不重复计数。

优化版的全请求结果（ms）：

| 设备无活动区间内的主线程范围 | B1 RoPE+SDPA | B8 RoPE+SDPA |
|---|---:|---:|
| Launch API | 42.704 | 41.202 |
| 同步/阻塞复制 API | 12.351 | 12.316 |
| 其他 runtime | 2.909 | 0.000 |
| ATen，排除 runtime | 178.902 | 174.836 |
| 未标记 | 76.974 | 91.594 |
| 无设备活动合计 | 313.841 | 319.948 |
| 请求观察窗口 | 391.485 | 418.120 |

Launch API 内的空档只占所见设备空档约 **13.61% / 12.88%**。
ATen 与未标记两类合计占约 **81.53% / 83.27%**。
这不是四类实际 CPU 耗时；ATen 包含 native 包装、分配器/TensorIterator 等，
未标记包含 Python、其他框架/native 工作、失去 CPU 调度和采集开销。

这个交集不是关键路径或因果模拟。不能说“消除 API 就能加速 13%”，
更不能把带采集的 42.704 ms 除以另一趟无采集耗时来估算收益。
API 本身亦可与设备计算重叠，不能把整段 API 时长视作串行损失。

### B1 Prefill / Decode

此处阶段是显式 CPU model-forward 窗口，设备忙碌仍取该窗口内全部设备活动，
不是按 GPU 时间猜阶段归属，也不同于原 `timeline.json` 中关联设备活动的包络窗口。
模型外选 Token、输出转换与末尾同步保留 `outside_forward`。

| B1 优化版阶段 | CPU 窗口 ms | 空档∩Launch ms | 空档∩ATen ms | 空档∩未标记 ms |
|---|---:|---:|---:|---:|
| Prefill（1 次 forward） | 49.966 | 5.922 | 23.536 | 9.565 |
| Decode（7 次 forward 合计） | 326.881 | 36.627 | 154.803 | 66.061 |

两阶段均有大量 API 外的范围；不是只在 Prefill 或只在 Decode 出现。
这两行不是完整分区，另有 runtime 等列未在窄表中展开，详见离线 JSON。

## 已有 Compile MLP 对照提供的约束

该实验是旧提交的独立配置，不是 RoPE+SDPA 上的直接融合收益测试。

| 原始 → Compile MLP | B1 | B8 |
|---|---:|---:|
| Kernel / Launch 次数 | 10,218 → 8,706 | 10,495 → 8,983 |
| 采集内 API 总墙钟 ms | 48.130 → 42.160 | 49.851 → 42.997 |
| 采集内未标记范围 ms | 161.229 → 181.976 | 162.312 → 178.639 |
| 独立无采集请求 ms | 281.064 → 286.472 | 291.706 → 284.700 |

减少 1512 次 Launch 确实伴随 API 范围缩短，但没有同比例的端到端收益。
同一份采集中的范围也发生迁移；不能把增加的未标记时间直接全算成 TorchDynamo 开销。
这些无采集值每组只有一次，是诊断对照，不替代已有完整多轮 Benchmark。

不能据此推断原生融合无效：原生融合可能同时减少 eager 张量操作、分配、包装及 Launch，
而不是只改变 Kernel 数；其实际收益需要队友实现自己的对照结果。

## 与队友 MLP 融合工作的衔接

已有 B8/16 Token 模块报表显示真实 `NewGELUActivation` 执行 432 次，产生 3456 次
CPU `hipLaunchKernel` 调用，即每次激活 8 次，约占全窗口 20,233 次 CPU Launch 的 17.08%。
如果仅把每次激活的 8 次降为 1 次，计数上可减少 3024 次，即约 14.95%；
这是调用数算术，不是速度承诺，也不约束更大范围的 MLP 融合。

这些 CPU 模块调用数来自既有原生父链报表。设备模块归属仍是 partial：
模块事件覆盖 95.48%、时长覆盖 98.29%，不能因 CPU Launch 已计数或 Accounting pass
宣称全部设备模块时长已经完整归属。

我方后续关注整个主机提交路径与 API 外工作，不重复实现队友的 MLP 融合，也不恢复 KV
连续性实验。若原生融合减少 API 外工作且无采集耗时随之下降，就可支持主机提交开销
的优化收益；单凭 Kernel 数变化还不足够。更大范围的 HIP Graph/批量提交可能覆盖更多
eager 调用，但其地址/形状稳定性和动态 KV 约束尚未验证，本报告不宣称其可用或承诺加速。

## 复现与校验

本地新增 `tools/analyze_launch_overhead.py`，只读取一份明确指定的旧 Trace：

```bash
python3 tools/analyze_launch_overhead.py /本次选定的旧Trace.json --output /新的离线输出目录
```

原文件不覆盖；输出 `summary.json` 和逐次 `launches.csv`，保留源 Trace 路径、SHA-256、
分析工具 SHA-256。设备→runtime 必须是唯一 correlation；runtime→ATen 必须是唯一
External id 且满足同 CPU 线程范围包含关系，缺失/歧义留 unknown，不按名称猜测。

本轮派生结果为 `data/launch-overhead-final/` 下的 8 个明确目录；
`validation.json` 记录守恒与已有报表交叉检查。8 份 Trace 中每个 Kernel 均可关联唯一 Launch，
Launch 的 External id 也均可找到唯一 CPU 算子。B1 的设备并集与原时间线一致，
主线程范围分区与原逐 Token 预算一致；没有重新归属或修改原始报表。

合成检查 `python3 tools/check_launch_overhead.py` 验证设备重叠并集、CPU/runtime 排他分区、
歧义关联、其他 CPU 线程、无阶段标记与设备重复记录；不冒充真实硬件性能验收。
