# Compile MLP batch 扩展与访存调查

调查日期：2026-10-29。状态：离线证据分析完成；后续 B8 时间线和硬件带宽采样尚未运行。
当前工作分支为 `feat/torch-compile`；本轮证据来自 `d46ef3b`，当前分支后续的输出权限提交 `5468f02` 不属于本轮实测版本。

## 证据目录与复核入口

只使用这一轮，未混入 earlier GELU、original 或 attention-core 的结果：

- 本地下载根目录：`/Users/hualaiwu/Documents/progen2_contest/data/data/torch-compile.compile-mlp.default.auto.8900jE`
- 服务器日志根目录：`/root/progen2-contest/data/torch-compile.compile-mlp.default.auto.8900jE`
- 服务器真实路径前缀：`/public/home/xdzs2026_b0651/progen2-contest/data/torch-compile.compile-mlp.default.auto.8900jE`
- 实测 Commit：`d46ef3bfb226c879cf5294e67210b3dde2293f02`；Torch 2.4.1、HIP 6.1.25065、BW/gfx936、FP32，配置 `compile-mlp/default/auto`。
- 实测记录保留 `?? checkpoints`，不是完全干净的服务器工作区。

以下所有 E/C 编号的文件路径均相对此根目录。实际大体积原始数据留在已忽略的 `data/`，不复制到源码目录。
[8900jE-audit.json](evidence/8900jE-audit.json) 保存 233 个实际读取文件的相对路径、大小与 SHA-256，含全部 216 个 MLP wrapper；移动目录后可按相对路径和 hash 复核。
[8900jE-timing-review.md](evidence/8900jE-timing-review.md) 是 luna-worker 对计时、波动和编译归属的独立复核，另列关键文件的完整 hash。

| 编号 | 证据文件 | 支持的检查 |
| --- | --- | --- |
| E01 | `commit.txt`、`configuration.txt` | 本轮版本和配置 |
| E02 | `bench/baseline/20261029T023958Z-feat-torch-compile-_l0gktab/result.json` | Baseline 的逐次 `loads[].runs[].time_s/same/total`、提交、环境 |
| E03 | `bench/compile-mlp/20261029T024522Z-feat-torch-compile-98c00bsh/result.json` | Compile 同口径结果 |
| E04 | `benchmark.log` | warmup 与重编译日志次序；各负载 `run 1` 为第 92、342、349、356 行 |
| E05 | `benchmark-backend.json` | `backend_events`、`compiler_entrypoints`、有界帧指标 |
| E06 | `diagnostic.json`、`diagnostic-backend.json`、`diagnostic.log` | 每次首次/复用请求的新增编译及耗时 |
| E07 | `profile/20261029T025130Z-feat-torch-compile-l6fp74o4/metadata.json` | 仅 B1/8 Token，scope、Hooks、设备活动统计 |
| E08 | 同 E07 目录的 `load1_b1_l32_g256.csv` | `TorchDynamo Cache Lookup`、`Torch-Compiled Region` 等 CPU 范围 |
| E09 | 同 E07 目录的 `load1_b1_l32_g256.device.csv` | 完整设备活动名、次数、累计 Duration；不是 DRAM 字节数 |
| E10 | `profile-backend.json`、`profile.log` | Profile 进程的编译记录与阶段 |
| E11 | `scope.json`、`scope.log` | 真实宽度 27 实例探针；缓存文件还包含该进程的编译产物 |

复核命令（本地，标准库即可；只读原始证据，仅写指定的审计输出）：

```bash
cd /Users/hualaiwu/.codex/worktrees/torch-compile/progen2_contest
python3 tools/audit_compile_mlp_scaling.py \
  /Users/hualaiwu/Documents/progen2_contest/data/data/torch-compile.compile-mlp.default.auto.8900jE \
  --output /private/tmp/8900jE-audit.json
```

## 观察：较大 batch 的 Compile 回退确实出现在本轮测量

均值为 5 次正式测量的算术平均；完整逐次值、min/max、样本 CV 见独立复核文件和审计 JSON。

| B/L/G | Baseline s | Compile MLP s | Compile 耗时变化 | Compile 总输出 tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 1/32/256 | 9.021015 | 9.016605 | -0.05% | 28.39 |
| 8/32/256 | 8.993666 | 9.323548 | +3.67% | 219.66 |
| 4/32/512 | 18.091646 | 18.638296 | +3.02% | 109.88 |
| 4/512/64 | 2.381455 | 2.424928 | +1.83% | 105.57 |

证据：E02/E03。全部 40 个测量输出均为 `same=total`，生成一致率 100%。
B1/B8 的 L/G 相同，可以讨论 batch 差异；B4 的其他维度不同，不能构成单因素 batch 扫描。
B8 总吞吐仍约为 B1 的 7.74 倍，因此是相对 Eager 的回退，不是总吞吐随 batch 增长而下降。
Baseline 在前、Compile 在后，仍未排除跨进程频率/负载状态变化；本轮低 CV 不能消除此混杂因素。

## 观察：没有持续重编译导致稳定阶段回退的直接证据

- E05：27 个入口、108 次后端调用、81 次重编译回调，后端累计 25.776219 s。
- E06：前两个负载首次请求分别新增 54 次后端调用；各负载的两次复用均无新增编译，后两个负载首次请求也无新增编译。
- E04：日志中的重编译都在前两个负载首个 `run 1` 结果之前；结合原 Benchmark 的 3 次 warmup，符合预热编译、随后复用的解释。
- 正式 `result.json` 没有逐次编译计数，因此仅凭日志次序不能严格划分每个编译事件属于哪一次 warmup/测量；不将这个解释升级成完整时间线证明。
- E05 仅保留 64 条 `frame_compilation_metrics`，但后端事件有 108 条。帧指标是有界历史，不能用于完整编译总量/耗时重建。

## 新观察：生成代码支持原地 GELU，而非新增大块激活拷贝

离线扫描 `cache/inductor/**/*.py`，找到 216 个含 MLP `extern_kernels.addmm` 的 wrapper，按输入 shape/stride 与 pointwise `size_hints` 分成 8 类，每类 27 个。
审计 JSON 的 `kernel_variants` 记录每类代表文件、`call_start_line`、完整 shape/stride、size hint 和全部同类文件；`generated_wrapper_inventory` 记录每个文件的操作结构。

| 编号 | 代表文件（相对证据根目录） | 输入 / GELU size hint |
| --- | --- | --- |
| C01 | `cache/inductor/pd/cpd47ulmhvrnqnj3itzo6nsqojef77y6mjugfdpun5n77qgbntfm.py` | B1/L32，262144 |
| C02 | `cache/inductor/y5/cy5kbu7qsytjm4sx6n45mk37pm57dhuomp4dlfahtlgf3sej6ay5.py` | B1/L1，8192 |
| C03 | `cache/inductor/yp/cypyyl2kpg6e2zofhfqiigmy56zujyg2k3nytx62xymgzwel73wi.py` | 动态 B/L1，16384 |
| C04 | `cache/inductor/se/cse4liqahc4hswrgduhdp7f6inyai4lvq3u6p5l32yyg25peqqvv.py` | 动态 B/L，2097152 |
| C05 | `cache/inductor/yw/cywijaawxswnessn7zbzvi62422hz26quucfmncdgrk7jltiyrty.py` | B1/L8，65536 |
| C06 | `cache/inductor/pj/cpjcgsswuzdj6w6xmeaby5edea4x4cahnfzqcb3hbwrfuflj4jei.py` | B1/动态 L，32768 |
| C07 | `cache/inductor/32/c32a5w5ywviixegwdmqv2w4owjdcnpkd6shjrpgpwxyr7gpu7jm7.py` | 动态 B/L1，65536 |
| C08 | `cache/inductor/ug/cuglhzkglpqxuphu4tirj7bfkrz6475vqaj6ovxgn36g6mvhl6hd.py` | 动态 B/L，131072 |

全部 216 个 wrapper 的 call 结构均为：

```text
分配 FC In 输出 → 外部 addmm(out=buf0)
              → 原地 Triton GELU(buf0)
              → 外部 addmm(out=buf2) → 输出 view
```

每个 wrapper 有 2 次 addmm、2 次输出分配；GELU 以 reinterpret view 复用第一份缓冲区，Triton 源码中有一个连续索引 `tl.load` 和一个 `tl.store`，没有 reduction。
未发现 wrapper 内显式的 `copy_` 或 `contiguous`，也未看到权重重排的显式实现。
因此，缓存代码不支持“Compile 在 MLP wrapper 中额外复制了一整份大张量”的说法。
外部 GEMM 库内部的 workspace、打包和实际重复访存仍未被这些 Python wrapper 揭示。

**缓存归属边界**：scope、diagnostic、Benchmark 共用磁盘目录（E05/E11）。形状签名相同的动态 wrapper 可有不同 size hint，不能随意选一个文件宣称就是 Benchmark 的 B8 Kernel。
上述 8 类是静态候选清单；缺少直接的运行时源码 hash/Kernel 关联，未唯一定位每次实测使用的具体 wrapper。

作为参考，上游 Torch 2.4.1 对带 bias、连续 3D 输入的 Linear 会 flatten 后调用 addmm，再 view 回原形状。
这与缓存中的矩阵形状相符，但上游代码不证明厂商库选用的 GEMM 算法或隐藏访存相同。
参考：[Linear.cpp 固定版本](https://github.com/pytorch/pytorch/blob/v2.4.1/aten/src/ATen/native/Linear.cpp#L51-L103)。

## 逻辑数据量不是实测 HBM 流量

从 C01–C08 的权重 shape 和 FP32 dtype，可计算单层 MLP 两组权重：
`2 × 1536 × 6144 × 4 = 75,497,472 bytes = 72 MiB`，27 层共 1,944 MiB（不含 bias）。
这份权重体积不随 batch 增大，不能把 B8 的权重读取量简单乘以 8。

单 Token 中间激活 `B × 6144 × 4`：B1 为 24 KiB，B8 为 192 KiB。
FC In 写回、GELU 读/写、FC Out 读取这一中间结果，若只按逻辑访问计数为 4 份，分别为 96 KiB / 768 KiB 每层。
这些数值未计 GEMM tiling、缓存命中、重复读取和其他输入输出，不能当作硬件字节计数或计算有效带宽。
融合减少了原激活表达式的多次逐元素执行，但没有将两次 GEMM 与激活完全融合，也没有消除中间结果落地。

## 新观察：CPU 路径值得与带宽一起排查

E08 中 B1/8 Token 的记录为：

| 行名 | Calls | Self CPU us |
| --- | ---: | ---: |
| TorchDynamo Cache Lookup | 216 | 3566.289 |
| Torch-Compiled Region | 216 | 23982.519 |

分别约 16.51 / 111.03 us 每次，不能将这两行随意相加或视为相对 Eager 的新增成本。
它们包含 Profiler 观测扰动；E07 实际 `module_scopes=true`，有模块 Hooks。
正式 Benchmark 未启用这些 Hooks，故该 CPU 开销不能直接外推到正常推理，也不能用 B1 证明 B8 的 guard 开销。
这也修正了旧 README 对现有脚本“未启用模块 Hooks”的描述：脚本未显式关闭默认 module scopes，实际以 E07 为准。

E07 的设备活动累计时长 79.118338 ms，而窗口墙钟约 536.224839 ms，二者口径不同。
不相除当 GPU 利用率，也不把原始 CSV 中 `contest_generate` 或模块范围的 device 字段与 Kernel 累加。

## 下一轮调查：需要什么证据才能定位

| 假设 | 当前状态 | 区分它所需的下一步 |
| --- | --- | --- |
| 稳定阶段反复编译 | 当前证据不支持；缺逐测量区间编译计数 | 保留本轮日志；新增时间线标记时在独立诊断入口做，不改正式计时 |
| 中间张量显式复制增加 | wrapper 静态检查不支持 | 对齐 B1/B8 Eager/Compile 的拷贝事件、输入 stride 和 GEMM workspace |
| CPU guard / 调度代价抵消融合 | 有可见 CPU 开销，但无 B8 对照 | B1/B8 同长度配对采集；显式关闭 module scopes，并在独立短 Trace 查看提交间隔 |
| GEMM 形状/算法差异 | 两次 GEMM 都仍存在，实际库算法未知 | 原始 MLP 与 Compile MLP 微基准，固定 B=1/4/8、Q=1/32、dtype/stride，分开 FC In、激活、FC Out |
| HBM 带宽限制 | 未取得 DRAM 字节数、带宽或 cache hit counter | 先确认厂商工具对 gfx936 的计数器支持，再对同一 Kernel、同一输入采样 |
| 单层微基准过度受缓存影响 | 尚未测量 | 同时做 1 层和 27 层权重工作集，报告首次编译及预热后数据 |
| 跨进程状态变化 | 未排除 | 同负载 ABBA 顺序重复；保留频率、温度和其他负载状态，不删异常轮次 |

阶段一可复用现有 Profiler 补 B1/B8、original/compile-mlp 的配对 8 Token 采集：显式使用
`--no-module-scopes`，分别保存配置、提交、backend sidecar 和独立目录。
如需主机提交间隔，再显式使用短 `--trace`；该窗口仍含 prefill，不能当作纯 decode 或完整 Benchmark。
另一个需要控制的因素是 `dynamic=auto` 的输入历史：单独启动 B8 进程可能得到 B8 专用图，
而正式 Benchmark 是先 B1 再 B8，可能得到动态 batch 图。配对采集应在同一 Solution 进程内保留 B1→B8 的顺序。
以下是由用户在服务器手动执行的补充采集命令，仅调用远端已有脚本，不依赖本次尚未推送的审计工具。
明确启用短 Trace 以检查提交间隔；这不是正式性能测量，也不是直接的 HBM counter 采样。

```bash
(
set -euo pipefail
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/torch-compile
git pull --ff-only origin feat/torch-compile
git log -1 --oneline
ls -lh tools/profile_inference.py torch_compile/core.py
mkdir -p data
pair_run=$(mktemp -d "$PWD/data/compile-mlp-batch-profile.XXXXXX")
echo "$pair_run"
git rev-parse HEAD > "$pair_run/commit.txt"
git status --short --branch > "$pair_run/git-status.txt"
for scope in original compile-mlp; do
  mkdir -p "$pair_run/$scope"
  PROGEN_COMPILE_SCOPE="$scope" PROGEN_COMPILE_MODE=default PROGEN_COMPILE_DYNAMIC=auto \
  PROGEN_COMPILE_REPORT="$pair_run/$scope/backend.json" \
  TORCH_LOGS=graph_breaks,recompiles \
  TORCHINDUCTOR_CACHE_DIR="$pair_run/$scope/cache/inductor" \
  TRITON_CACHE_DIR="$pair_run/$scope/cache/triton" \
    python -u tools/profile_inference.py --submission torch_compile \
      --load load1_b1_l32_g256 --load load2_b8_l32_g256 \
      --profile-tokens 8 --activities cpu+cuda --no-module-scopes --trace \
      --output-root "$pair_run/$scope/profile" \
      2>&1 | tee "$pair_run/$scope/profile.log"
done
)
```

阶段二的 MLP 微基准需要独立入口，保持原始方法和实际 FP32 参数形状，分别报告 CPU 墙钟与设备事件区间；设备事件区间也可能包含主机提交造成的空隙，不称为纯 Kernel 忙碌时间。
硬件计数器能力尚未验证，不建议直接套用其他 ROCm 架构的命令或指标名称。

**目前结论**：本轮较大 batch 的 Compile MLP 回退已被记录；静态代码显示了激活融合与缓冲区复用。
访存、CPU 调度和 GEMM 路径仍是待区分的原因，现有证据不足以宣布 memory-bound。
