# 完整Token验收：20261101-175013 启动阻塞

判定 **INCONCLUSIVE；不允许进入Gate2**。尚未启动A/C worker，没有完整生成、Token比较或路由观察结果。`same=0,total=0`表示未采集，不是0%一致率。Gate2、Benchmark、Profiler均NOT_RUN。

- 原包 `data/20261101-175013.raw-results.tar.gz`，SHA256 `3b40d2b796dc91727ab98c01599e2dabfa49c415bd8293ce34779b2cf13ffacb`，保持原样。
- 分支 `feat/mlp-block-dispatch`，HEAD `b1947042bd56b79a3eb7269fe4656bdffbd5b220`；运行前后identity一致。
- 唯一工作区条目为用户本轮实际回传的 `?? native-api-20261101T094546Z.tar.gz`，旧精确允许列表不含此文件，故在validate_checkout提前停止。
- 包内证据manifest逐文件哈希、记录的源码哈希与运行提交Git blob经本地只读核对通过。没有A/C.log、A/C输出、环境或runtime，不能从本包判断DCU运行时或Token数值。

修复仅将上述已确认的精确归档名加入既有允许列表；不读取/删除/覆盖归档，不使用native-api通配符，不修改候选、数值规则或模型。补充测试仍拒绝其他native-api归档名。原局部性能结果仍属于同一计算候选，但仍不能代替完整Token验收。

拉取修复后使用全新session重跑完整Token验收，保留本轮失败目录与原包。未因本次前置条件失败启动任何后续性能实验。
