# 下一步决定

**当前可晋级的性能候选：NONE。** 尚无本轮目标设备结果，不能回答哪项关闭已更快或哪项复活已成功。

最多保留以下两项优先研究方向，其余按冻结顺序保留筛选资格，不提前推荐合并。

| 方向 | 收益机会与来源 | 最小修改 / 主要风险 | 预期减少的成本 | 已有证据等级 / 后续最小实验 |
|---|---|---|---|---|
| A3 Native MLP关闭 | feat/mlp-block-dispatch。真实可测试的机会是：Graph之后原指定solution与默认ATen的设备成本可能重新排序；**未证明关掉更快** | 只把Decode闭包fc_in/fc_out换为原Linear，保留custom GELU和54项相关模块权重；默认GEMM归约及偏置实现可能带来数值差异 | 若默认设备实现更优，可能减少native GEMM/分配/bias路径成本；Python dispatch减少已被Graph覆盖，不能再把它算为收益 | 当前调用链已证实、历史Eager完整模型验证；Graph边际性能未知。先四公共Token/生命周期/捕获，再B1/B8 screen，值得继续才独立ABBA |
| R1 顺序双Add复活 | feat/fp32-residual-layernorm。历史严格局部数值可行、2→1 Kernel，Eager host成本败；Graph可能移除该失败条件。**净收益仍未知** | 只移植nan-right双Add和原保守compiler gate；不做LN、不改变两次FP32舍入；NaN/编译重结合/图内内存与调用语义需重新验收 | 消除中间Tensor及一次设备Add；不把单次Profiler设备时长差外推整模型 | 历史目标局部数值及调用性能失败有报告；新Graph结果NONE。独立会话先严格compiler/位模式/真实108边界/公共Token/生命周期，再B1/B8；不可与A1–A5叠加 |

A1/A2/A4/A5完成冻结初筛后如显示稳定相反方向，再根据完整证据调整优先级；不预设历史优化为负优化。即使REMOVE_BETTER，也只对本轮Decode修改范围和统一内存条件成立。

Attention out_proj/GEMV/FP32 Flash、低精度及已有覆盖路线不为了凑满两个复活候选而强行加入。R1是唯一当前有充分静态依据进入复测的历史复活方向。

所有原始证据和独立复核报告必须先交付，等待人工决定。任何自动合入integration/main均禁止。
