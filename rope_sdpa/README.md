# FP32 RoPE cache + SDPA

组合入口：`--submission rope_sdpa`。继承纯 RoPE Solution，构造时先准备输入无关的
FP32 sin/cos 表，再安装现有 `attention_core.core.install_sdpa`。
旋转公式、动态 KV、模型权重、FP32、公共生成接口及 baseline 不变。
本分支不启用 compile，也不包含量化或 KV 存储优化；纯 RoPE 分支保持独立。

后端沿用 `PROGEN_ATTENTION_BACKEND=sdpa-auto|sdpa-math|sdpa-flash`，默认 Auto；
布局沿用 `PROGEN_QKV_LAYOUT=native|contiguous`，默认 native。
四组对照统一使用 native。同一请求只设置一次后端上下文，强制后端失败直接报错，
不自动换后端重试。Auto 由 PyTorch 自行选择，不能据此声称实际使用了 Flash。

## 本地验证与边界

```bash
python tools/check_rope_sdpa.py
python tools/check_rope_sdpa.py --backend math
python tools/check_rope_sdpa_run.py
```

从真实上游源码提取 Attention，覆盖 medium 宽度及 rotary_dim=None，B1/B2、prefill、
逐 Token decode、带 past 的多 Token chunk 和新请求。对单独 SDPA 与组合版，严格检查
QKV、旋转后的 Q/K/V、Attention 输出、投影输入、KV 逐位一致；原始 Attention 的 KV
也必须逐位一致。相对原始 Attention 的最终输出沿用既有 SDPA 检查的数值容限
`rtol=2e-5, atol=2e-6`，不作为完整生成字符一致率验收。
组合与 SDPA 的最终输出差异单独报告，避免混入已观察到的 HIP 输出投影重复性问题。
另检查实际 Solution 构造、metadata、generate/reset 分派及后端异常传播。
没有完整权重的本地 CPU 检查不能证明 DCU 性能或完整生成结果。

## 服务器四组对照

分支：`exp/rope-sdpa`，从 `feat/rope-cache-opt` merge `feat/attention-core` 后接入组合入口。
先同步并检查工作区，切换/拉取失败时停止处理，不 reset/stash。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/rope-sdpa
git pull --ff-only origin exp/rope-sdpa
git log -1 --oneline
ls -lh rope_sdpa/solution.py tools/check_rope_sdpa.py tools/run_rope_sdpa.py \
  tools/profile_inference.py tools/benchmark_inference.py

# 显式请求短 Trace + 完整 Benchmark，Auto SDPA，正反顺序两轮
python -u tools/run_rope_sdpa.py collect --phase all --trace --backend sdpa-auto --rounds 2
```

脚本先跑纯 RoPE、纯 SDPA 和组合数值检查，然后按以下四组独立进程运行：

|组|作品目录|RoPE cache|Attention|
|---|---|---|---|
|baseline|baseline|关|原始|
|rope|rope_cache|开|原始|
|sdpa|attention_core|关|SDPA|
|combined|rope_sdpa|开|SDPA|

先采 B8、8 Token、CPU+DCU、关闭模块 Hooks 的短窗口，显式导出 Trace，分别要求
普通生成和采集生成 64/64。然后完整四负载，每组每负载预热3次、测量5次；第1轮
baseline→rope→sdpa→combined，第2轮反向。每组结束立即检查完整一致率，失败即停止，
不因进程正常退出就声称一致率通过。模型加载和表准备仍不计入 Benchmark 的生成时间。

每次创建新的 `data/rope-sdpa/<时间-分支-随机后缀>/`，保存配置、提交、工作区、每阶段
完整日志、原始 Profiler/Benchmark 文件、`summary.json` 和 SHA-256 `manifest.json`。
组合构造输出的实际 metadata 会核对：FP32/native、指定后端、27层 cache/SDPA、
1024位置、1张196608字节共享表、构造时准备完成。原始工具当前未在 metadata.json 中
保存 Solution metadata，因此组合信息取自对应阶段日志的 JSON 标记。

仅调查短窗口时可用 `--phase short --trace`；只跑完整 Benchmark 可用
`--phase benchmark`。两者都先做数值检查，不会自动复用另一次运行目录。
离线重做汇总须显式给本轮实际目录，不运行推理：

```bash
python tools/run_rope_sdpa.py summarize /本轮打印的实际完整目录
```

汇总比较主机 launch API 次数、设备 Kernel 活动数、真实 memcpy 活动名称及次数，
并交叉核对 Trace 与 Profiler metadata 的 launch 数。它们是不同指标，不能混为一谈。
未启用模块 Hooks，不声称做了模块归属守恒检查。短窗口含 prefill，单次无 Profiler 时间
及 Trace 时间不能替代完整 Benchmark；也不能与旧轮次拼接推断组合收益。
完整 Benchmark 每次输出须与既有 FP32 参考字符100%一致，最后比较每负载、每轮的
完整时间分布，重点看 combined 相对 rope 和 sdpa 是否均有收益，不预设收益相加。
