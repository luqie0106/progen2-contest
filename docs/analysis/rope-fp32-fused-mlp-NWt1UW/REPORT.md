# RoPE FP32 fused + MLP 组合结果审查

审查日期：2026-10-30。结果来源固定为 `data/data/rope-fp32-fused-mlp/full.NWt1UW`，
并核对同级四个正式测试原始目录；没有自动选取其他历史结果。
本轮用户在 DCU 运行，本地仅离线审查，没有发起服务器推理或修改运行时。

结论：本轮公开四负载的 FP32 生成一致率与组合安装配置通过；完整开发 Benchmark
和正式测试入口的所有配对均更快，支持保留组合为后续候选。
这不是完整 logits 逐位等价证明，也不是其他输入、环境或官方比赛成绩的保证。

## 来源及配置

- 运行提交：`48777bcc869c3f3eaa32d29a5b560f40b61069da`。
- 两父：RoPE `3c483f9df190e6f3caebd625ab87e85a9e2edc93`；MLP `ce2e210d163de52e4c16d902d06cef0474ddf037`。
- 各有记录的源码状态只有未跟踪 `checkpoints`，没有已跟踪修改。
- A=`rope_fp32_fused`；B=`rope_fp32_fused_mlp`，两边均固定 FP32、sdpa-math、native。
- B 的最终 metadata 确认 27 个 MLP 激活已替换；保留 27 层 SDPA、Expanded Cache 和 fused RoPE；没有 compile 或 KV 优化。
- 父构造阶段的 metadata 中 MLP 安装数量为 0、状态为 false；后续最终 metadata 为 27/true。不是激活安装失败。
- BW/gfx936，Python3.10.16，厂商 Torch2.4.1/HIP6.1.25065、Triton3.0.0、Transformers4.46.3。
- 初始完整权重哈希为 `545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2`，符合记录；正式 runner 每进程只检查字节数，不能声称四个正式进程分别重验了完整哈希。

## 精度与产物

三组完整四负载诊断分别为 fused 自对照、组合对原 Baseline、组合对 fused。
每组 4608/4608 Token 及 reference 对公开参考均相同，首分歧为空。
三组原始 capture.pt 均用原 `check_precision_diagnostics.py` 本地重算，报告完全一致。
reference/candidate 参数元数据均为 torch.float32。三组共享历史下的候选 argmax
与参考也全部一致，没有参考获胜 Token 排名下降。

下表为每负载、全词表、共享历史的最大绝对 logits 误差：

|负载|fused 自对照|组合对 Baseline|组合对 fused|
|---|---:|---:|---:|
|B1/L32/G256|4.57764e-5|6.10352e-5|6.10352e-5|
|B8/L32/G256|2.86102e-4|3.20435e-4|3.43323e-4|
|B4/L32/G512|1.90735e-4|2.13623e-4|2.36511e-4|
|B4/L512/G64|6.10352e-5|6.86646e-5|7.24792e-5|

三组各自 4608 个 logits 向量中 torch_equal 数量都是 0；自对照本身也不逐位相同。
不能把所有差异归因 GELU，也不能因数量级相近就断言 GELU 对 logits 没有影响。
最小参考 Top-1/Top-2 margin 出现在 B8/sample4/生成位置100：组合对 fused 为
3.20435e-4；该位置候选 margin 相同、允许 Token 的最大误差1.52588e-5，选择未变。
这只描述已测输入，不作为新的误差容差或所有输入的安全证明。

RoPE：41 组真实 HIP 张量全部位模式一致、负零差异为0；37份编译产物重新运行静态
算术门槛通过，185个产物文件哈希与记录一致，7个来源文件哈希与该提交一致。
GELU：11个元素数量的设备测试日志全部 max_abs=0、torch_equal=True；它们是固定
linspace 输入，不覆盖任意数据、所有特殊浮点值，也没有保存独立 GELU 编译产物。
RoPE 的严格算术产物结论不能套用到 GELU。组合构造的4项轻量检查通过。

## 增量性能：开发 Benchmark

四个进程 A1→B1→B2→A2，每进程四负载、各3次预热和5次测量，无 Profiler。
80项测量全部一致，92160/92160 个比较字符位置；重复位置不算独立统计样本。
每次JSON时间与日志六位小数、配置、负载、metadata、同一提交均核对。
保存的开发汇总已从所有逐次数据重算一致。

耗时下降=1-B/A；正数表示组合更快。

|负载|A1均值s|B1均值s|B2均值s|A2均值s|B1/A1下降|B2/A2下降|
|---|---:|---:|---:|---:|---:|---:|
|B1/L32/G256|6.721440|6.602886|6.590005|6.675685|1.764%|1.283%|
|B8/L32/G256|6.810679|6.569458|6.507216|6.754894|3.542%|3.667%|
|B4/L32/G512|13.476199|13.241188|13.256538|13.509198|1.744%|1.870%|
|B4/L512/G64|1.754551|1.729662|1.683754|1.749370|1.419%|3.751%|

全部实测时间的描述性总和 A=287.260085s、B=280.903536s，下降2.212820%。
该总和按本轮样本构成加权，不是官方分数或平均负载加速比。

A2相对A1依次为 -0.681%、-0.819%、+0.245%、-0.295%。长输入的B2相对B1
快2.654%，其配对收益1.419%/3.751%幅度差较大；B1长输入进程内标准差约0.0263s，
高于对应A1/A2。全部原始值、均值、标准差和范围保存在analysis.json，不删除慢样本。

## 增量性能：正式测试入口

四个进程沿用 run_recorded_test.sh → run_public_test.sh → public_test.py，
每负载1次预热/1次计时，A1→B1→B2→A2。四进程exit_code=0、16项计时全部一致，
18432/18432 个比较字符位置。四个进程按时间连续顺序运行，没有日志记录的重叠。
复制保存的三类原始文件与同级原始目录逐字一致，JSON时间与日志四位小数一致。

|负载|A1 s|B1 s|B2 s|A2 s|B1/A1下降|B2/A2下降|
|---|---:|---:|---:|---:|---:|---:|
|B1/L32/G256|6.664742|6.564798|6.619967|6.821803|1.500%|2.959%|
|B8/L32/G256|6.833747|6.473026|6.675475|6.913891|5.279%|3.448%|
|B4/L32/G512|13.411618|12.994860|13.193290|13.559121|3.107%|2.698%|
|B4/L512/G64|1.747874|1.715590|1.724128|1.759312|1.847%|2.000%|

正式计时的描述性总和 A=57.712108s、B=55.961133s，下降3.033982%；不是官方评分，
不与开发数据合并，也不从不同进程挑选每负载最优值拼成提交成绩。

正式A2相对A1依次慢2.357%、1.173%、1.100%、0.654%，B2相对B1也分别慢
0.840%、3.128%、1.527%、0.498%。这种进程状态变化意味着不能把B8最大5.279%
写成稳定收益，ABBA也不能保证完全消除非线性漂移。

## 判断与未证明事项

- 两类测试共16个配对方向全部正向，完整四负载未见生成不一致；支持保留该组合为当前候选。
- B8开发阶段两次收益约3.54%/3.67%，正式阶段约5.28%/3.45%，本轮增量证据较明确。
  B1、长生成和长输入也保持正向，但范围不应概括为各负载固定3%提升。
- 本轮只有一组开发ABBA及一组后续正式ABBA；不能把进程内5次重复作为5个独立进程，
  不声称统计显著性或任意机器/输入的稳定收益。
- 每进程开始前的8份ps快照未见Python进程，仅证明快照时可见进程情况；
  没有频率、温度、功耗或其他容器完整记录，不能排除外部状态变化。
- 没有本轮Profiler/Trace，不能确认组合实际kernel缩减数量，或把收益定量拆成
  GELU设备执行、launch、Python、allocator、DRAM节省；本轮不需要为了报表再采一次推理。
- 性能对照A已经包含原FP32优化，结果表示增加GELU的增量收益；原Baseline仅做精度诊断，
  未在本轮配对计时，不能由历史绝对时间或各分支收益相加推算组合相对原Baseline的成绩。

完整离线核对值与文件哈希在 `analysis.json`；核对代码为 `analyze.py`。
本次提交仅归档实验报告、统计摘要和离线复核代码；原始采集数据仍在被 Git 忽略的
data 目录，不随报告提交。运行时版本始终为上述 `48777bc`，不修改优化实现。


## 离线复现

完整原始数据需要同时保留 `full.NWt1UW` 和它同级的四个正式测试原始目录。
本报告目录的 `analysis.json` 是已复核统计及文件哈希摘要，不替代原始 capture、
编译产物或逐次计时数据。复现只读原始数据，派生输出写到另一个指定目录。

在仓库根目录、具有 Torch 的本地 CPU 环境运行（不要求 DCU，不启动推理）：

```bash
REVIEW_INPUT="$PWD/data/data/rope-fp32-fused-mlp/full.NWt1UW"
REVIEW_OUTPUT=$(mktemp -d)

# 从原始保存的 logits 重算三个报告，不执行模型。
for label in fused_self baseline fused; do
  python tools/check_precision_diagnostics.py "$REVIEW_INPUT/precision/$label/"*
done

# 校验 metadata、算术产物、哈希、原始计时和两个汇总。
python docs/analysis/rope-fp32-fused-mlp-NWt1UW/analyze.py \
  --input "$REVIEW_INPUT" --output "$REVIEW_OUTPUT" \
  > "$REVIEW_OUTPUT/analysis.log"

# 派生统计应与归档摘要完全一致。
python - "$REVIEW_OUTPUT/analysis.json" <<'PYCOMPARE'
import json, sys
from pathlib import Path
saved = json.loads(Path('docs/analysis/rope-fp32-fused-mlp-NWt1UW/analysis.json').read_text())
rebuilt = json.loads(Path(sys.argv[1]).read_text())
assert saved == rebuilt
print('PASS: archived analysis matches recomputation')
PYCOMPARE
```

若原始数据放在其他目录，只替换 REVIEW_INPUT，保留目录内部结构与同级正式记录。
本地重新读取原始 PT 的检查已经通过；CPU 侧离线通过不替代原始 DCU 采集事实。
