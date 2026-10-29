# FP32 RoPE cache：单因素消融

在 `feat/rope-cache-opt` 上恢复公共模型到原始 baseline，移除混入的 KV 诊断入口。`--submission baseline`
保持原始计算；`--submission rope_cache` 仅把 Attention 内的
`fixed_pos_embedding` 换为初始化时准备好的 sin/cos 查表。
不改变公共模型文件、baseline、动态 KV、旋转公式、SDPA、compile 或评分规则。
表沿用原始 CPU 相位计算、传到目标设备、在目标设备计算 FP32 sin/cos 的顺序。
不同 Attention 实例共享相同维度、设备及容量的表；不同 Solution 不共享可变全局缓存。
缓存不含输入和 KV，允许跨 reset/请求复用。超出已准备容量明确失败，不在生成时扩容。

## 本地与服务器数值检查

```bash
python tools/check_rope_cache.py
# 在服务器另跑，验证 HIP 的三角函数数值，不用 CPU 结果代替
python tools/check_rope_cache.py --device cuda:0
# 若逐位检查失败，仅诊断首个失败步骤，仍保留非零退出码；先不要跑性能
python tools/check_rope_cache.py --device cuda:0 --diagnose
# 可选：保留旧版最终输出逐位检查，用于投影可重复性调查
python tools/check_rope_cache.py --device cuda:0 --strict-output --diagnose
```

本地测试从实际上游源码提取 Attention 定义，无需完整权重或 Transformers。
严格检查表、QKV、旋转后的 Q/K/V、Attention 输出、输出投影输入和 KV 的逐位一致，
以及未安装实例不受影响。输出投影的最终浮点结果单独报告差异次数及最大绝对差值，
不以本检查默认通过宣称最终输出逐位一致。CPU 通过只证明本地实现；
长表与短表在 HIP 上是否逐位相同、完整模型序列一致率及速度仍须服务器验证。
`--diagnose` 在失败时额外执行 baseline 两次、cache 一次，使用相同输入和过去 KV，
比较表值、QKV、旋转后的 Q/K/V、Attention 输出、输出投影输入、最终输出及 KV。
这些有额外拷贝的调用只用于定位数值差异，不能当作性能数据；所有边界均不设误差容限。

2026-10-29 用户的 Torch 2.4.1 / HIP 6.1 诊断在 8 Token prefill 后的单 Token decode 显示：
表值至输出投影输入、KV 全部逐位一致；baseline 重复运行的最终输出差值为
`2.98023224e-08`，baseline/cache 差值为 `5.96046448e-08`。
因此原本将最终输出逐位相同作为缓存验收条件，混入了未改变的输出投影本身的重复性问题。
默认检查改为严格验证上述边界；`--strict-output` 保留旧条件，供显式调查。
此记录不证明所有形状均相同，不确定具体底层 Kernel 原因，也不替代完整生成的字符一致率。

## DCU 验收步骤

实现及后续检查修订发布在 `feat/rope-cache-opt`。若 pull 失败，保留现场处理，
不能 reset 或自动 stash。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-cache-opt
git pull --ff-only origin feat/rope-cache-opt
ls -lh rope_cache/core.py rope_cache/solution.py tools/check_rope_cache.py \
  tools/benchmark_inference.py tools/profile_inference.py

python tools/check_rope_cache.py --device cuda:0
```

数值检查通过后先采集同一 B8 输入的 8 Token 窗口，baseline 与 cache 各自独立进程、
相同预热和 Profiler 配置，显式导出 Trace。关闭模块 Hooks，与之前 B8 配置一致。

```bash
mkdir -p data/rope-cache
rope_run=$(mktemp -d "$PWD/data/rope-cache/ablation.XXXXXX")
export ROPE_RUN_ROOT="$rope_run"
echo "$rope_run"
git rev-parse HEAD > "$rope_run/commit.txt"
git status --short --branch > "$rope_run/git-status.txt"
for group in baseline rope_cache; do
  python -u tools/profile_inference.py --submission "$group" \
    --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda \
    --no-module-scopes --measure-unprofiled --trace \
    --output-root "$rope_run/trace/$group" || break
done
```

对本轮确切目录做离线检查，不查找其他旧目录。以下检查完成状态、输入和两次一致率，
并统计原始 Trace 的 memcpy 方向和 Runtime API 调用次数。它不猜测 memcpy 的源码归属。

```bash
python - <<'PY'
import json, os
from pathlib import Path
from collections import Counter
root = Path(os.environ['ROPE_RUN_ROOT'])
for group in ('baseline', 'rope_cache'):
    files = list((root / 'trace' / group).glob('*/metadata.json'))
    assert len(files) == 1, (group, files)
    meta = json.loads(files[0].read_text())
    assert meta['status'] == 'completed'
    assert meta['git_commit'] == (root / 'commit.txt').read_text().strip()
    assert Path(meta['submission']).name == group
    assert meta['solution_metadata']['precision'] == 'fp32'
    assert len(meta['loads']) == 1
    row = meta['loads'][0]
    assert row['id'] == 'load2_b8_l32_g256'
    for result in (row, row['unprofiled_consistency']):
        assert result['same'] == result['total'] == 64
        assert result['consistency_rate'] == 1.0
    trace = json.loads((files[0].parent / (row['id'] + '.trace.json')).read_text())
    events = trace['traceEvents']
    assert any(e.get('cat') == 'kernel' for e in events), 'No captured kernel events'
    copies = Counter(e.get('name') for e in events if e.get('cat') == 'gpu_memcpy')
    runtime = Counter(e.get('name') for e in events if e.get('cat') in ('cuda_runtime', 'hip_runtime'))
    print(group, 'memcpy=', dict(copies), 'hipMemcpyWithStream=', runtime['hipMemcpyWithStream'])
PY
```

审查 `hipMemcpyWithStream` 和 Trace 的实际 `gpu_memcpy` 方向、次数、Duration，
以及 `aten::copy_`/相位构造/sin/cos 是否减少。27 层 × 8 步 = 216 是待验证预测，
不能要求所有 copy 消失，也不能凭次数相近逐条命名为 RoPE。
配对开关只支持因果消融；逐条归属仍需真实 correlation、调用栈或独立范围证据。
SDPA 分支 timeline 的 correlation 覆盖率针对 Kernel launch，不是 memcpy→ATen 归属率。

需要模块归属守恒时，另做启用 `--module-scopes --module-report` 的短采集，
再运行 `python tools/check_profile_accounting.py <本轮实际输出目录>`；
不要对上面关闭 Hooks 的采集声称模块守恒已通过，也不要混用两种配置的时间。

短窗口检查通过后运行完整四负载、多轮 Benchmark，正反顺序各一轮：

```bash
for label in round1-baseline round1-rope_cache round2-rope_cache round2-baseline; do
  group=${label#*-}
  python -u tools/benchmark_inference.py --submission "$group" --warmup 3 --repeat 5 \
    --output-root "$rope_run/bench/$label" || break
done
```

逐个检查本轮 `result.json` 的完成状态、四负载、每次 `same/total/consistency_rate`，
再比较相同负载的完整生成时间分布。构造不计时，cache 必须在构造中准备完毕。
保留原始结果、日志及提交号；短窗口单次时间和 Trace 活动并集均不能代替 Benchmark。
循环中的失败会停止后续组；只有所有预期组均存在且完成才能验收。

## 给 SDPA＋compile 分支的审查交接

- 需要本提交的 `rope_cache/core.py`、`solution.py`、`check_rope_cache.py` 与本文档，
  以及原始服务器产物和环境/提交记录。无需复制已有旧 RoPE 分支的 KV 诊断模型。
- 本分支已有独立 Benchmark、Profiler 和模块归属检查，纯 RoPE 验收无需 SDPA/compile
  测试文件。若要复现 B8 时间线汇总，应由组合分支复用其 `timeline_report.py` 及检查，
  不要把优化模型代码合入本分支。组合分支的 `run_timeline.py` /
  `check_sdpa_compile_results.py` 只认识旧四组，不能直接验证新增 RoPE 组。
- 后续组合必须在同一实际模型实例上，按 **RoPE cache → SDPA `_attn` → compile MLP**
  的顺序安装；原始 baseline 对照必须完全未安装缓存，所有组固定 FP32/native layout。
  本提交只交付纯 RoPE，不声称已实现或验收组合入口。
- 第一轮需要 baseline/RoPE 两组证据；随后再做 SDPA/SDPA＋RoPE 配对。
  若要解释原四组结果，扩成原四组 × cache 开/关共八组，独立进程和编译缓存，
  同负载、正反顺序、完整 Benchmark；另采相同配置 B8 8 Token Trace。
- 含 compile 的组复用原编译记录，确认测量窗口无新增编译；组配置、缓存准备状态、
  原始 CSV/Trace、完整一致率和文件清单必须随结果交付。不能把旧 B8 单次结果与
  新缓存的多轮结果混在一起断言收益，也不能预设缓存和 SDPA/compile 收益可相加。
