# 手动服务器验收与复现

用户已在c88d1da完成本轮测试，实测结果及限制见 [RESULTS.md](RESULTS.md)。以下保留复现流程。

原入口 `rope_expanded` 与基点 f881ea36 的运行时代码逐字一致，候选入口为
`rope_fp32_fused`。以下都在同一新分支/提交上比较二者，不切换其他功能分支。
各阶段独立执行，失败即停并回传原始日志/本轮目录，不能以放宽断言或切换精度解决。
不修改服务器既有工作区，不安装或替换 Torch/Triton/DTK。

## 1. 同步和数值/编译门槛

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-fp32-fused
git pull --ff-only origin feat/rope-fp32-fused
git status
git rev-parse HEAD
ls -lh rope_fp32_fused/kernel.py rope_fp32_fused/solution.py tools/check_rope_fp32_fused.py tools/rope_fusion_artifacts.py
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
mkdir -p data/rope-fp32-fused
ROPE_RUN_DIR=$(mktemp -d "$PWD/data/rope-fp32-fused/pair.XXXXXX")
export ROPE_RUN_DIR
printf '%s\n' "$ROPE_RUN_DIR"
python tools/probe_rope_fusion_environment.py --output "$ROPE_RUN_DIR/environment.json"
# 确认原对照入口、模型、SDPA、KV、公共测试和计时器未改；预期无输出
# 若服务器有dirty文件，即使是旧实验改动也要先核对，不能当作干净基点验收
git diff f881ea36bb6c9b1d68bfc25b0f15d6d970c89113 -- baseline progen2/models attention_core rope_cache rope_sdpa rope_expanded public_test.py tools/benchmark_inference.py
# 只编译/执行独立小张量RoPE，不加载模型，不做完整生成/Benchmark
python -u tools/check_rope_fp32_fused.py --device cuda:0 --output "$ROPE_RUN_DIR/tensor"
# 离线检查本轮小张量记录和每个产物的门槛
python - "$ROPE_RUN_DIR/tensor" <<'PYCHECK'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
d = json.loads((root/'result.json').read_text())
assert d['status'] == 'passed' and d['device'] == 'cuda:0'
assert d['case_count'] == 41 and d['artifacts']
assert all(c['bitwise_equal'] and c['signed_zero_mismatches'] == 0 for c in d['cases'])
for a in d['artifacts']:
    report = json.loads((root/a['path']/'assessment.json').read_text())
    assert report['passed'] and all(report['checks'].values())
print('HIP tensor/artifact saved-result gate passed; generation remains untested')
PYCHECK
```

保存全部 kernel-* 内的 TTIR/TTGIR/LLVM IR/AMDGPU 汇编/HSACO、metadata 和 assessment。
静态门槛检查禁用 FP fusion/flush/reorder，至少两次 fmul 和 fadd，拒绝 fsub、
relaxed flags、FMA/MAD与机器码v_sub*_f32（包含 encoding suffix）。这不是形式化等价证明：还需检查负号
路径和 denorm 模式。任何字段/源码/机器码不符合预期都停下复核，不自动绕过。

41组张量包括四负载对应的 medium prefill/decode 布局、Q/K、全head、部分旋转、
chunk、非零 storage_offset、非连续/零stride广播/置换、独立 sin/cos stride、
位置1023及1024边界、四对FMA敏感消去、负零、次正规和大有限值。
四个边界case各遍历16种有限值的全部256对；另做32条lane的CPU原始符号路径检查。
不宣称覆盖 NaN payload。`torch_equal` 与 int32 位模式相等分开记录，后者含负零。
同张量还调用实际 FusedRopeTables 绑定核对；本地 CPU 模拟没有运行这个 HIP 产品路径。

## 2. 完整四负载 token / logits（不计时）

若另开 shell，先重复上面的完整同步段和两个环境变量，并设回刚才打印的确切
`ROPE_RUN_DIR`，不得按“最新目录”猜测。先确认上一阶段通过。

```bash
ls -lh tools/diagnose_precision.py tools/check_precision_diagnostics.py
# 同后端/同实现自比较，用于识别完整模型运行间波动
python -u tools/diagnose_precision.py --submission rope_expanded --reference rope_expanded --top-k 10 --output-root "$ROPE_RUN_DIR/precision-self"
# 本实验主对照，默认全部四负载完整生成；不得加 --max-new-tokens
python -u tools/diagnose_precision.py --submission rope_fp32_fused --reference rope_expanded --top-k 10 --output-root "$ROPE_RUN_DIR/precision-fused"
# 对各自终端打印的本轮确切目录执行，需替换下面占位路径
python tools/check_precision_diagnostics.py /本轮precision-self实际目录
python tools/check_precision_diagnostics.py /本轮precision-fused实际目录
```

要求每负载自由生成 same=total=公开负载 B*new_tokens，exact_match=true；reference 对
公开参考也须全部一致。保存共享历史/自由生成的 logits 误差、Top10、margin、首次分歧。
不能用自比较的波动为融合失败开脱；局部 RoPE 位模式失败先定位，不放宽断言。
完整 logits 与最终 token 的判定分开，短窗口不能代替完整一致性。

## 3. 四负载无 Profiler Benchmark，两轮反序

同一个权重文件、同设备空闲状态、同 Torch/HIP/线程/后端/布局/精度环境；
保存权重和输入 SHA（下面大文件哈希发生在计时外），不要启用其他优化分支的开关。

```bash
ls -lh tools/benchmark_inference.py progen2/checkpoints/progen2-medium/pytorch_model.bin
sha256sum progen2/checkpoints/progen2-medium/pytorch_model.bin progen2/checkpoints/progen2-medium/config.json progen2/tokenizer.json public_test_data/public_cases.json > "$ROPE_RUN_DIR/assets.sha256"
python -u tools/benchmark_inference.py --submission rope_expanded --warmup 3 --repeat 5 --output-root "$ROPE_RUN_DIR/round1-rope_expanded"
python -u tools/benchmark_inference.py --submission rope_fp32_fused --warmup 3 --repeat 5 --output-root "$ROPE_RUN_DIR/round1-rope_fp32_fused"
python -u tools/benchmark_inference.py --submission rope_fp32_fused --warmup 3 --repeat 5 --output-root "$ROPE_RUN_DIR/round2-rope_fp32_fused"
python -u tools/benchmark_inference.py --submission rope_expanded --warmup 3 --repeat 5 --output-root "$ROPE_RUN_DIR/round2-rope_expanded"
sha256sum -c "$ROPE_RUN_DIR/assets.sha256"
```

如实际部署采用不同权重格式，先按现有部署确认实际加载的文件并记录其 SHA，不假定
同名目录就是同权重。原 Benchmark 未修改，不在计时内保存编译产物或加 Hook。
预热会覆盖完整生成的 offset，避免首次编译进入正式计时。

以下离线脚本只读这个全新 pair 目录的四组结果，不选择旧结果。它检查完整负载、
每次一致率、同提交/设备环境，输出全部逐次时间和两轮汇总。

```bash
python - "$ROPE_RUN_DIR" <<'PYBENCH'
import json, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
cases = {c['id']: c for c in json.loads(Path('public_test_data/public_cases.json').read_text())['loads']}
environments = set()
means = {}
for round_id in (1, 2):
    for version in ('rope_expanded', 'rope_fp32_fused'):
        paths = list((root/f'round{round_id}-{version}').glob('*/result.json'))
        assert len(paths) == 1, paths
        d = json.loads(paths[0].read_text())
        assert d['status'] == 'completed'
        assert d['warmup_per_load'] == 3 and d['repeat_per_load'] == 5
        assert len(d['loads']) == 4 and {l['load_id'] for l in d['loads']} == set(cases)
        environments.add(tuple(d[k] for k in ('git_commit','torch','hip','device')))
        assert Path(d['submission']).name == version
        total_s = 0
        for load in d['loads']:
            c = cases[load['load_id']]; runs = load['runs']
            assert len(runs) == 5 and [r['iteration'] for r in runs] == [1,2,3,4,5]
            assert load['new_tokens'] == c['new_tokens'] and load['batch_size'] == c['batch_size']
            assert all(r['same'] == r['total'] == c['batch_size']*c['new_tokens'] and r['exact_match'] and r['consistency_rate'] == 1 for r in runs)
            times = [r['time_s'] for r in runs]; total_s += sum(times)
            means[round_id,version,load['load_id']] = statistics.mean(times)
            print(round_id, version, load['load_id'], 'runs=', runs, 'mean=', statistics.mean(times),
                  'stdev=', statistics.stdev(times), 'min=', min(times), 'max=', max(times), 'sum=', sum(times))
        print(round_id, version, 'all_loads_sum_s=', total_s)
assert len(environments) == 1, environments
for round_id in (1,2):
    for load_id in cases:
        old = means[round_id,'rope_expanded',load_id]
        new = means[round_id,'rope_fp32_fused',load_id]
        print(round_id, load_id, 'latency_reduction_pct=', 100*(1-new/old))
PYBENCH
```

## 4. Kernel/host launch、host/device 时间与瓶颈

先同配置 B8/8 Token 短窗口（含 prefill），主对照均不加细粒度标注；
再用原独立包装入口标注 rope.apply。原采集框架和归属算法不改。

```bash
ls -lh tools/profile_inference.py tools/profile_rope_expanded.py tools/analyze_launch_overhead.py
python -u tools/profile_inference.py --submission rope_expanded --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --measure-unprofiled --trace --output-root "$ROPE_RUN_DIR/profile-reference"
python -u tools/profile_inference.py --submission rope_fp32_fused --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --measure-unprofiled --trace --output-root "$ROPE_RUN_DIR/profile-fused"
python -u tools/profile_rope_expanded.py --submission rope_expanded --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --trace --output-root "$ROPE_RUN_DIR/marked-reference"
python -u tools/profile_rope_expanded.py --submission rope_fp32_fused --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --trace --output-root "$ROPE_RUN_DIR/marked-fused"
# 对上面四份本轮确切Trace分别离线分析；每个output必须全新，不能用旧目录
python tools/analyze_launch_overhead.py /本轮实际目录/load2_b8_l32_g256.trace.json --output /本轮实际目录/launch-analysis
```

检查原算子 CSV 的 CPU self/total、host launch API scope 时间和数量、真实
设备 Kernel Duration 与区间并集、H2D/D2H、gap、关联覆盖率。host API墙钟不是纯CPU
消耗；设备累计Duration不是设备墙钟；Profiler窗口idle不是可回收时间。

带标注对照：432个 CPU rope.apply，每个旧6/new1是理论目标；实际按
设备correlation→runtime→External id→CPU op/同线程父范围关联，不能用设备时间猜。
Triton launch可能直接落在user_annotation而没有ATen父op：应沿runtime的真实
External id检查CPU user_annotation范围，缺失/歧义标partial，不能凭Kernel名补齐。
单看原通用分析器的 `operator=unavailable` 不代表Kernel未执行。
Kernel实际数和host白名单launch数分别验收，不预设一一对应。

需要确认热点转移时，另做相同配置的两个模块报表（不代替上述主对照）：

```bash
python -u tools/profile_inference.py --submission rope_expanded --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --module-scopes --module-report --module-expand transformer.h.0.attn --output-root "$ROPE_RUN_DIR/modules-reference"
python -u tools/profile_inference.py --submission rope_fp32_fused --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --module-scopes --module-report --module-expand transformer.h.0.attn --output-root "$ROPE_RUN_DIR/modules-fused"
python tools/check_profile_accounting.py /本轮modules-reference实际目录
python tools/check_profile_accounting.py /本轮modules-fused实际目录
```

复用报表比较Attention Self/host launch是否下降，以及Linear/SDPA等占比是否上升；
不把比例变化说成绝对时长变慢，不跨加嵌套Total或算子/模块Self。
仅关联到模块范围的Triton设备活动可能没有Direct ATen行，保留该事实。
若捕获为partial，报告实际覆盖率，accounting通过不等于完整归属。

请回传整个确切 pair 目录、完整终端日志、git状态/提交号，至少包括tensor产物、
precision captures/JSON、四份benchmark result.json、profiles的metadata/CSV/Trace和离线结果。
先完成阶段1再决定是否继续，不能从本地模拟或短窗口宣称完整DCU验收通过。
