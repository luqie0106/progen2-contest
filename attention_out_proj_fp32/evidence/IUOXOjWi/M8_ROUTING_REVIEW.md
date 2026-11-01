# P2 模块路由成本审核：NO-GO

原包 `m8-routing-20261101T103248Z.tar.gz` SHA256 `3a4288441a39fad2167b2c6783612e57bc737c45399fc02af4a66ecd37cd4406`，完整原包随本目录保存。运行提交 `eb36ac470942542f20c89a7471bd65dc695cdddd`，两阶段completed_micro_only、退出0、干净工作区、同一已验证native二进制。Torch2.4.1/HIP6.1.25065，CPU threads1，TF32=false/highest。

本地独立审核216条raw计时、108对完整组合；无重复/缺失/非有限/负计时。两阶段54条fresh finite/bitwise标记全部通过（每层Default/native0/9325各3次），未新增成功输出副本，因此不宣称CPU重算了这些标记；前轮已保存的完整数值输出独立复算不变。

## 实际 nn.Module 调用与保护分支

A调用原生nn.Linear，B使用同样的nn.Module调用、eval/nograd/bias/shape/dtype/contiguous/device检查、输出分配和ctypes路由。模块共享真实FP32权重，未修改真实模型。index0是native GEMM_EX Default控制，9325是前轮单会话观察后选定的唯一候选。不扩大搜索。

正gain表示A wall减B wall，单位μs：

|路线|平均wall gain|诊断95%区间|A wall中位数|B wall中位数|正向pair/36|
|---|---:|---|---:|---:|---:|
|Default/Default|-1.258|[-3.579, 1.339]|78.035|80.441|15|
|0|-5.197|[-6.503, -4.044]|80.616|85.530|2|
|9325|-2.789|[-3.785, -1.777]|81.320|84.380|2|

9325三个实际层平均gain分别为-2.219/-3.264/-2.885μs；native0为-6.257/-5.211/-4.122μs。两路线在所有三层的平均均为负。native0只有2/36正pair，9325只有2/36正pair。Default/Default控制区间跨0；用户要求的稳定正收益条件没有成立。

区间算法与上轮相同：10000次、seed20261101、12个repeat-index block（每block含三层固定tensor），只是单会话未修正多重比较的诊断区间，不是跨服务器/跨日结论。未额外定义接受阈值。没有声称可由单会话估计固定的全模型百分比损失。

## Kernel 与 Trace

三个Trace各3个kernel，9/9通过“kernel correlation → 唯一runtime launch → 同pid/tid严格包含CPU scope”的归属验证。沿用显式correlation政策，不使用日志警告涉及的ac2g flow start；不按External id与user scope数字碰撞强行归属。

Default/native0/9325仍为同一个完整kernel符号和相同grid/block。Default三次27.52/27.36/27.52μs，native0为27.84/27.20/27.36μs，9325为26.72/26.88/26.88μs。Profiler固定顺序的单次观察不能证明约1μs变化是稳定kernel收益。

## 决定

**NO-GO：停止当前8项候选/受保护Python路由的接入方向。** 前轮F.linear direct约4μs的小幅收益没有在实际nn.Module调用+必要分支下兑现。没有观测到更快native kernel；路由成本没有形成可用预算。index0对照也未提供净收益。

不继续模型接入、短窗口候选A/B或完整Benchmark；这属于用户允许的P2前置门失败后提前停止，不是用微基准替代端到端成功。M=1/4仍在严格数值门失败，decode布局仍NO ISSUE。

本结论仅针对本轮有限候选与实现；没有穷尽152项，也没有比较所有可能的C++路由，不证明Default在所有实现/机器/输入上全局最优。不自动扩展候选或编写更复杂实现。原始数据、完整数值失败输出和所有Trace保留。
