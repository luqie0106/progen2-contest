# 完整 Decode Graph KV 分桶：第一阶段审计

> 2026-11-02按新prompt快速收敛：保留两档原型；只补必要真实BW证据，默认不开展完整多阶段验证。
> 多Graph捕获和跨请求复用的官方许可未专项确认，技术设计不构成合规认定。当前结论见DECISION.md。

日期：2026-11-02。分支 `feat/graph-kv-bucketing`。
冻结基点 `2a0b0bde8c0f9570660aabe53e23fba58cd7a425`，不是远端 HEAD。
独立 worktree：`C:/Users/wl/progen2-contest/graph-kv-bucketing-worktree`。
该提交的真实 DCU 证据随后归档于 `d5c8dcc:reports/full-step-graph/20261101-231834/`。
REVIEW.md 和 raw/identity.json 一致指向测量提交 2a0b0bd。

## 官方边界

已阅读 docs/BASELINE.md、INTERFACE.md、SUBMISSION.md 和 PROFILING.md。
public_test.py 在 reset 后同步，再计时 generate，结束后同步。
计时包含编码、传输、Prefill、KV 复制、Decode、输出转换；模型加载与统一预热不计。
保留 FP32、原权重、20 氨基酸固定顺序 argmax。不能改变测试器或按正确性/速度走不同路径。
正式运行任何 capture/replay 错误必须退出，不允许 eager 回退。

## 源码审计

`full_step_graph/solution.py` 的 generate 调用 `_allocate(batch,length+count)`。
54 个 KV 张量形状均为 `(B,16,P+G,96)`，float32，27 层。
Prefill 写入 `[0,P)`，输出第一个 Token；随后执行 `G-1` 次 replay。
第 j 次 replay（j 从 1 开始）写入位置 `P+j-1`，有效 KV 长度为 `P+j`。
`_step` 将完整 `_keys[layer]` 和 `_values[layer]` 传入 math SDPA。
布尔 visible mask 控制语义可见性，不改变传入 K/V shape；不能由此断言厂商实际 kernel 的全部成本随长度线性变化。
Graph 内位置、输出 counter 和 visible 都在设备上更新。

| B/P/G | 容量 C | 有效 KV 范围 | Replay 数 | 平均无效比例（长度口径） | KV 本体 MiB |
|---|---:|---:|---:|---:|---:|
| 4/32/512 | 544 | 33–543 | 511 | 47.06% | 688.5 |
| 1/32/256 | 288 | 33–287 | 255 | 44.44% | 91.125 |
| 8/32/256 | 288 | 33–287 | 255 | 44.44% | 729 |
| 4/512/64 | 576 | 513–575 | 63 | 5.56% | 729 |

KV 字节数 = `2*27*B*16*C*96*4`。不含权重、graph private pool、工作区及输出。
平均有效长度 `P+G/2`。最后一个生成 Token 不再送入模型，因此没有有效长度 P+G 的 replay。

## 两档设计（v2成本证据门槛已通过，原型待DCU验收）

实现入口`graph_kv_bucketing/solution.py`继承冻结Graph，原固定容量源码不变。
S=`ceil((C//2)/32)*32`并限制不超过C。四负载S/C为160/288、160/288、288/544、288/576。
短/长replay数分别128/127、128/127、256/255、0/63；最后一项没有切换。
各shape最多Capture两张图，保留各自logits引用，结果读取最后实际执行的图。

共享长容量 KV 存储，只在 capture 时令 SDPA 使用固定前缀 view：短档 S、长档 C。
位置小于 S 的 replay 使用短图；在有效长度 S+1 时单向切到长图。
两图写同一 KV、input、position、visible、counter 和输出 Token 地址，切换不复制 KV。
短图 mask 同样取 `[:S]`。保留长 cache 的 batch/head stride，不能假定前缀 view contiguous。
图内不能动态改变 shape 或 Python 分支；host 依据已知 P/G 选择 replay 次数，不读取设备位置同步。
两图各自 capture 会执行 dummy 写入；必须在真实 Prefill 之前 capture 完毕并清状态。
两图输出/logits 生命周期需分别持有；不要未经验证共享 graph memory pool。
初筛仅 B4/P32/G512，选 S=288、C=544：短档 256 次、长档 255 次、切换 1 次。
第二张图的 pool 额外显存必须实测；共享 KV 本体不等于 graph 内存免费。

## 理论上限

设完整 Decode 中 SDPA 时间占比为 f，完全消除 SDPA 的极端上限为 `1/(1-f)`。
f=10% 时最多降时10%、1.111倍；f=40% 时最多降时40%、1.667倍。
若成本与 KV 长度线性，逐步精确长度的 B4/P32/G512 上限降时为 `0.470588*f`。
两档 288/544 的长度工作量下降为 `256*(544-288)/(511*544)=23.575%`。
因此 f=10%/40% 时，两档理想 Decode 降时只有 2.358%/9.430%。
这些是假设模型，不是测量。SDPA 固定开销和非线性会压低收益；计入 Prefill、清零、复制、capture 等完整生成收益还会下降。

## 独立路由候选

入口graph_kv_bucketing_routed/solution.py仅按(B,P,G)=(4,32,512)启用两图，其他形状调用原固定Graph方法。
同B/C可能对应不同P/G，路由发生变化时不能只凭原缓存key=(B,C)复用图；当前实现主动使旧图失效，重新准备。
共享一份模型权重，不创建双模型。各请求仍自行计算Prefill与输入相关KV。
新路径实际数值与性能待真实BW验证，原通用两档入口及证据不修改。
