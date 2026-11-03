# B8 空档三指标复核

仅扩展本地离线分析；未修改实验实现、分支、服务器源码或既有归属算法。复用5filqE四份Trace。

## 精确口径

每段空档[start,end]来自所有捕获kernel/copy/memset的区间并集之补集。用唯一correlation连接对应runtime。对所有未来捕获设备活动分别取最早API进入和最早API返回时间，裁剪到空档内，形成三段互斥区间。每段及汇总均检查三段之和等于原空档。包含prefill，未声称纯decode。

1. Host Submission Delay：空档开始至任一未来捕获工作首次进入HIP API。另保存紧接空档的设备活动所关联runtime进入时间差；两者不混用。
2. API in-flight：已有未来工作进入API，但尚无任何未来工作API返回。这并不表示GPU尚未收到任务，尤其阻塞复制可能先执行后返回。
3. Submitted-but-waiting代理：已有未来工作API返回至设备恢复忙碌。缺少硬件队列时间戳，不宣称GPU确切接收时刻。也不把API进入以后所有时间都叫队列等待。

|B8指标|Eager ms|custom ms|变化 ms|
|---|---:|---:|---:|
|Host/API进入前|241.663|291.929|+50.266|
|API进入后、首次返回前|43.918|44.964|+1.046|
|API返回后的等待代理|55.984|56.253|+0.269|

总空档341.564→393.146 ms，增加51.581 ms。
API返回后等待代理占总空档：16.39%→14.31%。
紧接空档下一活动关联API的正进入延迟样本中位数：22.708→33.684 µs。负值代表API在空档开始前已进入，不纳入正延迟中位数。

此前“空档开始时无已提交后续活动”的98%左右是按整段空档分类，不是API进入前实际持续时长；不能把它解释为98%全部在等主机。新的三段积分口径修正了这个歧义。

## Profiler Overhead：尚需服务器实测

既有完整无Profiler Benchmark对custom-gelu两轮有正向收益，但生成长度不同，不能从8 Token Profile减去256/512 Token Benchmark。现有5filqE没有measure_unprofiled对照，无法证明51.58 ms增加在无Profiler下存在。

新增 tools/run_gelu_overhead_pair.sh，仅调度现有profile_inference.py；CPU-only和CPU+DCU分别在eager/custom四配置中正序、逆序共8进程运行。每进程保留B1→B8，--measure-unprofiled在相同输入、相同8 Token下先计时无Profiler生成，再进行采集。每配置两个独立进程，不能视为精确统计定论。

每项比较profiled_wall_time_s与同进程unprofiled_wall_time_s的差和比值，保留正反轮次；核验两项一致率。metadata的phase_times_s.profiler_stop_and_collect、key_averages和chrome_trace_export作为采集总成本另报，不加进已保存的生成计时。CPU-only无设备时间线，不能计算GPU空档；无Profiler只有墙钟而无空档，不能直接声称测出相同51.58 ms设备空档。

若无Profiler相同短窗口没有相同回退而CPU+DCU有，支持采集放大了差异；CPU-only也有则说明仅主机事件采集也可能参与。若无Profiler也慢，才进一步检查wrapper路径和运行状态。两种Profiler模式的差异不能直接叫精确设备采集开销，因为运行状态与顺序仍可变。

本次归档包含调度脚本、三段分解数据及更新的离线复算脚本，不包含DCU实测结果。提交后仍需推送，服务器才能拉取新脚本。


## 运行与复算

服务器须先确认 feat/mlp-optimization、无源码改动和无冲突实验，再正常拉取已推送提交；不得在其他分支直接运行 pull。

```bash
cd /root/progen2-contest
git status
git branch --show-current
ps aux | grep -i "[p]ython"
# 确认状态后继续
git pull --ff-only origin feat/mlp-optimization
git log -1 --oneline
ls -lh tools/run_gelu_overhead_pair.sh tools/profile_inference.py
bash tools/run_gelu_overhead_pair.sh
```

离线复算：

```bash
python docs/analysis/gelu-profile-5filqE/analyze.py /本地归档/gelu-paired-profile.5filqE.tar.gz --output /本轮派生结果目录
```
