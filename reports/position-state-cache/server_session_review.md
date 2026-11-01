# session-83f1hg7s：A1 停止原因与修复

2026-11-01。用户回传目录：`data/position-state-cache/session-83f1hg7s`，原运行提交`6a6d5b925c1c1351c6c920ba18b1db435352ea77`；Torch2.4.1/HIP6.1.25065/device BW，model_config记录Transformers4.46.3。本地只读分析，没有访问服务器或重新推理。

## 停止点

**Confirmed：** A1在`position_state_worker.py:61`的`model_config`身份比较失败，发生于模型加载之后、第一项warmup和正式计时之前。原Benchmark result为failed、`loads=[]`。不是Token差异，也不是Position cache forward报错；GenerationMixin提示不是此次退出异常。

旧worker把`config.to_dict()`的内存字典直接与数值阶段runtime.json读回的字典比较。Transformers4.46.3会把id2label键转为int，JSON保存后键则变为str；`{0: 'LABEL_0'} != {'0': 'LABEL_0'}`。已保存配置确实有`id2label={'0':'LABEL_0','1':'LABEL_1'}`。上游语义见[固定版本configuration_utils.py](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/configuration_utils.py#L225-L228)。

**Confirmed：** 该序列化差异足以触发旧比较，离线回归已复现并验证修复。旧脚本在比较成功后才写A1/runtime.json，因此本次失败没有留下A1内存配置的完整快照；不能声称已逐字段排除所有其他潜在差异。新版先保存实测runtime，再严格比较，后续真实差异仍会被拒绝。

修复仅把model_config转换成与文件相同的JSON表示；不删字段、不忽略配置变化、不放宽浮点或Token容差。模型源码、候选运行时、权重、原Benchmark和计时逻辑未改。

## 已完成的真实DCU步骤

| 负载 | A same/total | B same/total |
|---|---:|---:|
| load1_b1_l32_g256 | 256/256 | 256/256 |
| load2_b8_l32_g256 | 2048/2048 | 2048/2048 |
| load3_b4_l32_g512 | 2048/2048 | 2048/2048 |
| load4_b4_l512_g64 | 256/256 | 256/256 |

**Confirmed：** A/B各4608/4608；本地重新对照原公开参考、所有保存输出及A/B彼此，原数值gate通过。GPU位置层检查20组、小模型forward16组也通过；position-values自身标记完整生成NOT_RUN仅说明该检查器的局部范围，完整生成来自后续numerical-A/B两个独立阶段。

微基准已完成。下表为host enqueue中位数，单位µs；不是端到端生成或纯GPU计算时间。

| offset/length | 原arange | hit | growth | launch API计数（原/hit/growth） |
|---|---:|---:|---:|---|
| 0/32 | 29.520 | 18.305 | 36.191 | 1/0/1 |
| 32/1 | 29.320 | 18.345 | 36.025 | 1/0/1 |
| 0/512 | 29.910 | 18.245 | 36.410 | 1/0/1 |
| 512/1 | 29.445 | 18.125 | 36.515 | 1/0/1 |

hit观察不到白名单launch API，0不能普遍解释为所有设备活动都为零；该get源码仅view元数据操作，与该观测一致。growth比原构造慢，不能当作免费增长。微基准已见局部收益，**整体仍NEED_MORE_EVIDENCE**：A1没有正式测量，ABBA不存在，不能判端到端成功。

## 复核与后续

本地`python3 tools/check_position_state_workflow.py`通过新增回归：复现整数键/JSON字符串键差异；规范化后相等；n_positions或标签值改变仍不相等。原数值/Benchmark不一致拒绝测试保持通过。未在本地模拟真实DCU修复后A1通过。

按RUNBOOK拉取修复后，重新运行完整流程，自动使用新session。原session、失败状态、数值结果和micro结果保留不回写；不把旧gate改成新SHA，也不绕过源身份检查强行续跑A1。

## 原始输入校验值

相对本session目录的SHA256：

- `manifest.json`: `3b2f8edd42afb1caaa821813fbfcf921b6f0ef26185fd87b68d5eee665995990`
- `A1.log`: `8f121b2b58d8335bde2c34dab4405d707b7de88f130a2e864034e39fa85069a9`
- `numerical-A/result.json`及`numerical-B/result.json`: `1a0f5cf6ca817ab066d98e05517197fc1068098016b758963a33428f0ce0985b`
- `position-values.json`: `1956fe0e0e652f32b41c681c4e2b3ee27f3dfc0b96c380a9991cdb1b57e4fce5`
- `micro/result.json`: `3c850028e967b6d65777bbb8bf50ff5a9ebbe57dd55b761594543082f10faef3`

原产物在忽略的data目录及用户回传zip中；本次未清理或覆盖它们。
