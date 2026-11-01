# 候选边界与收益约束

路径行号均基于 README 指定 Baseline。证据含义：Confirmed=原始源码/关联 Trace，Inferred=静态推导，Unknown=无直接观测。所有数值收益均须包含替代 Kernel 成本。

|候选/融合位置|原始 ATen / Runtime / GPU|优化方式|数值风险|收益来源|证据|最小验证|决策|
|---|---|---|---|---|---|---|---|
|A1 Block i:275最终 Add → i+1:262 ln_1|add → hipLaunchKernel → elementwise；native_layer_norm → hipLaunchKernel → vectorized LN|返回 y 与 LN(y)，保留下一层 residual|高：LN reduction/affine改变；双输出接口|一次launch与y的一次读取，不能删除y写入|边界Confirmed；节省Inferred；延迟Unknown|h.0→h.1，[1,1,1536]，y和z逐位及全生成检验|Need More Evidence|
|A2 Block26:275 → ln_f:523|同上|限定无hidden states消费者，可能省末层y物化|高；特殊接口和归约|launch/memory，仅一处每步|边界Confirmed；实际消费者需约束|末层，[1,1,1536]，完整logits/token|Need More Evidence，非首选|
|B1 Block:275 两个 Add|2×aten::add → 2×hipLaunchKernel → 2×elementwise|单Kernel顺序执行 RN32(a+m)，再RN32(t+x)，返回y|低但非零：禁止重结合、别名、编译器宽化|一个launch，临时t的写和读|独立Kernel Confirmed；t流量Inferred|h.0，[1,1,1536]，固定真实a/m/x，bitwise y；详见下一实验|Need More Evidence；唯一首选验证|
|B2 out_proj或fc_out epilogue + Add|GEMM → Dropout(identity) → Add|修改GEMM epilogue/现有优化Kernel|高：GEMM累加及原舍入边界改变|launch/memory|跨模块依赖Confirmed|须另外授权GEMM路径和严格数值评估|No-Go（本轮范围）|
|C 独立 ln_1/ln_f|native_layer_norm → hipLaunchKernel → vectorized LN|独立Triton LN替换|高：归约树/rsqrt/FMA|可能compute/host；通常不减launch|现有已是单Kernel Confirmed；优势Unknown|1536归约，B1/B8真输入与stride，bitwise/token和计时|Need More Evidence，优先级低|

不存在本 Block 内 Attention → Add → 第二LN → MLP 的边界。不能在 Attention 后先加 x，再让 MLP 使用这个结果。

## 静态资源上限，不是加速预测

令 N=B*S*1536（float32）。双 Add 融合删除 t 的一次写和一次读，即最多8N逻辑字节；原三输入总读取及y写仍需保留。B1 decode为12288字节/Block，B8为98304字节/Block；27层分别331776/2654208字节/步骤。这是逻辑访存，不是实测 HBM 流量，缓存可能吸收。

B1候选全覆盖每步最多省27个launch（54→27 Add Kernel），8步骤最多216个；host最多少27次对应launch调用，实际Python提交变化须测。A1若只融最终Add+LN，跨26层最多26个launch/step，保留原第一Add；连末层A2则27。y读理论少4N，跨层y写不能去掉。若把两个Add和LN全部融合，可少2个launch/边界，但增加归约和接口风险，不作为首选。

独立LN原为单Kernel，替换不能先验减少launch；更不能认定Triton更快。A/B各方案不同时叠加计收益。

双Add窗口GPU总活动B1=1707.040、B8=1164.639 us只是全部原Add消失的极端设备活动预算；替代Kernel仍有成本，且这不是端到端时间上界。补充核对已拆出第二Add的原设备活动预算：B1=843.360、B8=529.120 us/8步骤窗口（含prefill）；替代融合Kernel的增量成本Unknown，不能直接当作净收益。无法从API时间、GPU时间和等待时间相加得到关键路径收益。B1有提交优化的合理动机，B8逻辑节省字节更大，当前无可辩护的加速排序。


## 真实实验对候选B1的覆盖结论

以上表格是初始离线候选审查。后续nan-right修正版在矩阵/扩展/真实Block0上严格位一致通过，并用真实Trace证明Kernel 2→1及正分配12288→6144字节。然而real-input.VH7Vr1五区块微计时host B/A中位2.339347、event B/A中位4.199755，当前调用版本最终NO-GO，不继续扩大实验或集成。详见real_input_VH7Vr1_review.md。该结论不自动替代未实现的跨层LN方案的数值/性能证据。
