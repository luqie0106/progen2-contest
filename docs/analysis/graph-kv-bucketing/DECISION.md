# 决策：PROCEED_TO_MINIMAL_TWO_BUCKET_PROTOTYPE

四独立进程交错测量支持缩短KV有稳定组件收益。SDPA组件估计占Decode30.19%–30.39%。
288/544两档预计降低Decode约2.88%–2.95%，节省0.135–0.140秒；不是完整生成实测收益。
原Graph精确SDPA归因仍缺失，但重复组件证据足以开展最小原型。

543/544差异主要来自关联aten::mul的generic/vectorized设备活动路径，BMM并非主要差额来源。
收益不能简单按长度线性外推，前缀view stride需真实保留并实测。

已实现两档共享KV原型及先Token后性能的独立进程驱动。保留冻结权重、FP32、greedy、Prefill及Decode计时范围。
Capture/replay失败直接退出，无Eager回退。尚未在DCU验证原型，不宣称两档Token一致或性能通过。
下一步先完整Token验证，失败即STOP；通过后先筛B4/P32/G512，稳定通过再继续其他三负载。
独立worktree基于真实验证提交2a0b0bd。未合并integration/main。
