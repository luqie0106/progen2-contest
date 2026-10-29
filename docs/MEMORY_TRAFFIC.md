# gfx936 四组显存流量诊断

## 实测依据（2026-10-29）

服务器：Torch 2.4.1、HIP 6.1.25065、BW / gfx936。DTK v1 rocprof 已实际采集成功。
v2 列计数器时在导入派生指标阶段失败，当前不采用 v2，不修改系统安装或指标文件。

长期证据目录：

- `/public/home/xdzs2026_b0651/progen2-contest/data/memory-traffic/tool-validation.1oMRKs`
- `/public/home/xdzs2026_b0651/progen2-contest/data/memory-traffic/window-validation.O1hogT`

8 / 32 / 128 MiB 的 fill/add 探针，默认 FetchSize/WriteSize 都报告约一半逻辑量。
原始计数验证 32 个 TCC 实例均可读取，前后各 16 个实例都非零。
gfx936_expr 继承 gfx9_expr 的 EA0 求和只含 16 个实例，EA1 求和含 32 个实例。
128 MiB 探针 EA1 为零；全部 EA0 实例写请求计数为 2,097,152，均为 64B，
换算 134,217,728 bytes，正好 128 MiB。加法读取为 134,219,968 bytes。
因此不使用默认 FetchSize/WriteSize，也不将它们一律乘 2。

已通过窗口实测：`rocprofiler_stop_queue_callbacks()` 排除 fill，
`rocprofiler_start_queue_callbacks()` 开启后只捕获 add，再关闭排除 mul。
三个开关均返回 0，CSV 恰好一个 add Kernel，SQ_WAVES 非零。
Python 使用 RTLD_NOLOAD 访问已有 v1 库；找不到库、接口失败均直接报错。

## 采集范围和口径

独立新增 tools/collect_memory_traffic.py 和 tools/run_memory_traffic.py，
不修改 baseline、模型、generate、公共测试、Benchmark 或现有 Profiler。
四组：baseline、仅 SDPA Auto、仅 compile MLP、SDPA Auto + compile MLP。
后三组使用同一 sdpa_compile 入口；FP32、native QKV layout、动态 KV，compile default/auto。
SDPA Auto 不代表 Flash。未启用 Attention/Block 编译。

每个组、负载、读/写方向均使用独立进程与编译缓存。
加载和三次同正式输入的短窗口预热关闭计数；重置后，仅一次 generate 和结束同步开启计数。
默认 B1、8 Token，含 prefill 和开头 decode，不是独立 decode 或完整 Benchmark。
正式输入、完整参考来自 public_cases.json；完整参考先校验，再截取对应新 Token 前缀。
预热和采集均核对前缀一致性，捕获窗口有新增编译或不一致即失败，日志保留。
窗口期间无模块 Hooks，不嵌套 Kineto，也不修改 correlation 归属算法。

读写两次执行分别采集全部 32 个实例，共每方向 128 个原始计数列。
先分别求 EA0/EA1 的请求数 R 和指定大小请求数 S，再计算：

- read bytes = sum over EA0, EA1 of `32*S32 + 64*(R-S32)`。
- write bytes = sum over EA0, EA1 of `32*(R-S64) + 64*S64`。

保留 raw CSV、rocprof 原始目录、完整 Kernel 名称、编译事件、配置、commit、验证证据副本、
采集时 metrics.xml 和 SHA-256 清单。缺失实例列、负数/非整数计数、重复 dispatch、
全零流量、混合 GPU 或不完整生成结果仍报错，不补零。
指定大小请求数大于总请求数时，该 dispatch 不计算字节数，保留其完整原始计数到
invalid-counters.json。该方向和受影响 Kernel 的总 bytes 为 null，状态 partial；
known_bytes 仅为其他有效行的小计，不能替代总量。记录有效事件数比例、采集时长比例，
它们都不是字节覆盖率。不钳制差值、不增加容差、不自动重采；继续后续独立进程。
涉及 partial 的流量百分比比较输出 n/a。workflow completed 只表示所有进程完成，
应另外检查 traffic-summary.json 的 status 与每个方向的计数状态。
CSV gpu-id 是工具的原始 ID，本环境探针为 8；不将其误当 PyTorch cuda:0 的数字 0 过滤。

结果为**已捕获 Kernel 的 TCC/EA 事务流量**，不包括独立 DMA/memcpy，也不是全进程 HBM 流量。
此换算由连续张量探针校验，不声称覆盖所有原子操作、互连或厂商未说明的事件语义。
不同方向的 Kernel 行不按序号拼接；每个 pass 单独汇总和比较。
计数器采集会改变调度和 Kernel 时间，保存的时长仅诊断；不据此计算正常推理有效带宽、
设备利用率或宣称 memory-bound。性能仍参考无计数器的完整 Benchmark。
不按 Kernel 名称猜测模块归属。kernels.csv 按原始 Kernel 名称汇总，不人为标注 Attention/MLP。

## 服务器步骤

```bash
cd /public/home/xdzs2026_b0651/progen2-contest
git status
git branch --show-current
git pull --ff-only origin exp/sdpa-compile-mlp
ls -lh tools/run_memory_traffic.py tools/collect_memory_traffic.py tools/memory_traffic.py

# 先跑单负载 baseline，验证真实模型的窗口与计数
python tools/run_memory_traffic.py collect \
  --tool-validation "$PWD/data/memory-traffic/tool-validation.1oMRKs" \
  --window-validation "$PWD/data/memory-traffic/window-validation.O1hogT" \
  --group baseline
```

上述单组跑通后，可运行四组（默认全部组，默认 B1、8 Token）：

```bash
python tools/run_memory_traffic.py collect \
  --tool-validation "$PWD/data/memory-traffic/tool-validation.1oMRKs" \
  --window-validation "$PWD/data/memory-traffic/window-validation.O1hogT"
```

显式增加 `--load load1_b1_l32_g256 --load load2_b8_l32_g256` 可在同一轮采集 B1/B8。
每个负载仍是独立进程，不与前一负载共享编译历史，不与旧实验的 B1→B8 编译次数混为一谈。
本工具只做各配置的访存诊断，不重跑完整 Benchmark，不自动采集额外 Trace，不自动重试。
所有输出保存项目 data/memory-traffic/ 的新目录，不使用 /tmp 保存诊断结果。
离线重算必须指定本次打印的 Run root：

```bash
python tools/run_memory_traffic.py summarize /本次实际完整目录
```

本地检查：`python tools/check_memory_traffic.py`。仅 CPU/模拟测试，不等于 DCU 验收。
