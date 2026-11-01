# extended.vI9djg：60组扩展数值验证审查

结论：**GO（仅进入真实Block0固定输入复核与微计时准备）**；整体集成/比赛验收仍为 **NEED MORE EVIDENCE**。本次不自动启用模型中的候选、不修改参考或运行新DCU实验。

## 原包身份

原包：artifacts/extended.vI9djg.tar.gz；SHA256 `39d88c37e6c006efc684d09f9bf0d53a01d2df085995910e5fddfd4435a17f7a`。
运行提交 `707fbfe5baf25793775c565a3b11306793c1a0eb`，variant=nan-right；服务器Torch 2.4.1。原记录status=completed，60/60 passed。

CPU复核通过44项源码与运行Git blob的哈希、600个文件的清单哈希、60个case覆盖顺序及case.json/result一致性。保存的inputs.pt/outputs.pt均通过直接哈希；已将候选y与原生y的int32位模式独立逐元素比较，不依赖allclose或仅信任布尔摘要。原包不回写。

## 覆盖与结果

|维度|覆盖|
|---|---|
|shape|B1 decode [1,1,1536]；B8 decode [8,1,1536]；B1 prefill [1,32,1536]|
|输入族|随机完整位模式、有限位模式、随机NaN payload/符号/quiet-signaling、极值及相消|
|各输入族配置数|15|
|输入offset三元组（float32元素）|(0,0,0)、(1,1,1)、(1,2,3)、(3,5,7)、(4,8,12)|
|实际输入指针mod256|0、4、8、12、16、20、28、32、48|
|有效元素三元组总数|1,259,520（含同一数据在不同offset重复）|
|候选与原生y位差异|0|
|重复性|每case3次，native_t/native_y/candidate_y均稳定|
|输入完整storage不变|60组均通过|
|保存输入的prefix/suffix canary|CPU独立复核通过|
|编译门|60组均通过|

同shape/输入族的数据在5组offset中完全一致，故不是1,259,520个独立随机样本。所有输入仍是连续view，未覆盖非连续或共享storage别名；不支持的非连续输入继续明确拒绝。偏移只覆盖已列值，不能声称任意对齐均通过。没有B8 prefill、P512、其他hidden维度或多设备结果。

## 跨版本seed重放限制

最初reviewer要求本机按seed重新生成完全相同随机序列。实测服务器Torch 2.4.1与本机2.11.0+cpu生成的随机整数位序列不同：45个随机相关case不能在本机仅靠seed重建；15个固定极值case可重建。此限制不归因于候选数值错误，也不能声称已在本机复现服务器PRNG输出。

复核器现显式记录server/reviewer版本及逐case重建状态，使用原包完整哈希输入位模式作为数值证据，并检查finite/NaN输入族性质、跨offset输入相同、真实stride/offset及保护区。相同Torch版本的重建不一致，或无随机性的极值样例不一致，仍拒绝。NaN符号/payload位一致条件未改变。新增CPU回归覆盖此区分，17项工具测试通过。

独立输出验收比较的是原包candidate_y_bits和native_y_bits，不受本机浮点Add或PRNG算法影响。本机没有执行GPU Kernel。仅凭seed无法跨版本复现是保留原始inputs.pt的理由。

## 下一项最小实验

在同一源码/环境身份下新采集Block0首decode的真实a/m/x及live y；把nan-right作为显式隔离候选回放，先验证live anchor、参考重复性、候选输出及原edge均逐位一致。通过后只对固定真实输入做同步ABBA微计时，保存原始样本、目标编译产物及实际2→1 Kernel证据。

该实验应包含实际Python提交/分配成本并区分stream-event跨度和同步host时间；不将两者相加，不从微计时外推全模型速度。不改Attention、QKV、MLP GEMM、LN或集成入口。当前replay默认仍是original；不可直接运行旧replay冒充修正版成绩，需要准备显式variant选择与来源记录。

若真实输入不逐位一致或微收益落在噪声内，停止该候选。通过后才考虑B8、prefill和四负载完整Token/端到端ABBA，不自动merge。此报告仅作下一阶段决定，真实输入工具升级与计时尚未开始。

## 复核

`python residual_add_experiment/review_extended.py --archive reports/fp32-residual-layernorm/artifacts/extended.vI9djg.tar.gz --out <新摘要.json>`

工具需CPU PyTorch读取可信本工具生成的Tensor原包，不访问GPU；原始证据、跨版本重建限制及摘要extended_vI9djg_analysis.json一并保留。
