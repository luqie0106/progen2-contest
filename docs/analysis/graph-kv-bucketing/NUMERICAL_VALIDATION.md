# 数值验证状态

## 非目标形状回归输出复核

测量HEAD b4475ad，真实BW指定环境；24次计时完整输出20480/20480位置一致。
三个非目标负载均实际route_active=false，只Capture1张固定Graph，计时Capture增量0。
FP32缓存、同形状54个KV指针、counter/position/visible及Replay次数正确。
历史18048位置路由Token证据通过文件哈希与不变模型/算子源码验证后复用，不写成新一轮重测通过。
本轮没有新增logits/ULP或底层Graph API Trace。



## B4专用路由真实BW验收

测量HEAD d7da742，完整A/B Token ID及字符串18048/18048一致；计时样本16384/16384一致。
新增同B4/C544请求序列：P32/G512→P512/G32→P32/G512，route_active为true/false/true，Capture累计7/8/10。
每次位置543、visible543，counter分别512/32/512；最终完整Token与固定图及参考一致。
因此同容量不能错误复用另一条路由Graph的问题已覆盖。原四负载不同内容A/B/A检查也通过。
正式样本无重新Capture，同形状54个KV指针稳定，FP32缓存与设备状态通过离线复核。
这是目标BW真实输出验证，不是CPU模拟；没有logits/ULP或新底层Graph API Trace，不宣称相应证据已具备。



## 正式复测数值结论

测量HEAD 2d3fa93，真实BW指定环境。完整A/B Token门槛13824/13824一致。
B4与B1各40次正式计时输出共92160/92160位置与公共参考及同轮固定图Token ID一致。
54个KV指针同形状稳定，正式Capture增量0，FP32 cache和最终设备状态正确。
本轮NO_GO由B1性能稳定性失败触发，不是数值或Graph状态失败。仍未保存logits/ULP数据。


## 最新：两档真实BW完整Token通过

测量提交c803bd1，BW gfx936 / Torch2.4.1 / HIP6.1.25065。
四负载逐一执行原输入/不同输入/原输入，无调用方reset，A固定容量与B两档保存的完整Token ID及字符串13824/13824一致。
其中两次公共输入共9216个位置与公开参考逐字符一致；不同输入输出与同轮A完整比较。
B4快筛8次正式生成（A/B共计）16384/16384位置匹配公共参考和同轮A Token ID。
同形状54个KV指针稳定，FP32 cache、counter、position、visible与Replay数通过离线复核；正式样本无重新Capture。
两档状态连续性有完整Token和最终设备状态证据；尚无切换瞬间所有KV的逐位快照。
没有保存logits，不把这些结果当作整模型浮点逐位相同或ULP误差验收。
以下保留为历史状态，其“待测”描述由本节取代。

两档原型已实现，尚无分桶真实DCU Token一致率。
v2固定容量四进程的保存输出已独立复核8192/8192一致，这不是两档验收。
首轮真实 DCU 采集已返回：固定容量B4/P32/G512的worker完整公共字符串比较通过，报告100%。
本轮脚本没有保存输出字符串，因此离线仅能确认其通过分支，不可独立重算Token一致率；后续必须保存实际输出。
本地 Torch 2.11.0+cpu、HIP=None、cuda_available=False，不能完成 DCU 验收。

冻结基点的归档 REVIEW.md 记录三组公共 Token 13,824/13,824、正式测量输出138,240/138,240；
这些是历史固定容量 Graph 的证据，不能代替分桶验证。
历史 logits 最大差约 3.05e-5–4.58e-5，Token 一致不代表逐位数值一致。

若第一阶段通过，先完整比较固定容量和分桶的全部 Token ID 和字符串，再允许性能筛选。
必须保存双方实际输出、逐位置比较结果和首个差异；任何差异立即停止。
改变 SDPA 长度可能改变 FP32 GEMM/softmax 归约，不能靠尾部 mask 推导数值必然相同。
覆盖 S-1/S/S+1 边界、同形状不同内容 A/B/A、无外部 reset、B1/B8/B1；
检查54个 KV 指针、position、counter、visible、最后 logits，以及两图最后输出的正确选择。
全部生成步骤按自回归依赖顺序执行。
