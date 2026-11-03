# P0：RoPE sin/cos 预展开缓存

## 分支与证据边界

从本地 `exp/rope-sdpa` 的 `6f32dee1aab154f29f799c251a04955c92f4a978` 创建
`feat/rope-expanded-cache`，worktree 为
`/Users/hualaiwu/.codex/worktrees/rope-expanded-cache/progen2_contest`。
原主工作区在 `feat/sdpa-fp16` 且干净；没有切换、修改或合并该工作区。
基础分支包含真实 merge `dd16e31` 和组合入口提交 `10f71a5`，不是 FP16 分支。
`c98b3aa` 与 `bcda80ae3027d5a177476cbc3586f386bbf147e5` 均不是实验基点的祖先。
后者与基点的 merge-base 为 `51055ddecae7aed7d309281060088fad575e0377`。

旧对照入口保留为 `rope_sdpa`，新入口为 `rope_expanded`。二者都显式选择
`PROGEN_ATTENTION_BACKEND=sdpa-math`、`PROGEN_QKV_LAYOUT=native`。
本轮不修改 FP32 baseline、模型源文件、Attention core、KV、生成、权重、精度或 Benchmark。
未执行服务器、DCU、完整模型 logits/生成或性能验收。未推送；远端尚无本次改动。
下列服务器命令只供后续授权同步以后执行。本地提交号通过 `git rev-parse HEAD` 获取。

用户提供的 Flash FP16 1971/2048（96.24%）、约 0.8%–2.1% 收益及 BF16 波动
是队友已有服务器记录，不是本实验复现。本轮不引入或修复 Flash。

## 原实现审查与共享依据

- `fixed_pos_embedding`：`inv_freq = 1/(10000 ** (arange(0,d,2)/d))` 在 CPU
  计算；位置外积后 `.to(x.device).float()`，再 sin/cos。
  基数固定为 10000，没有可训练参数；输出均为 FP32 `[L,d/2]`，连续 stride `(d/2,1)`。
  默认浮点 dtype 会影响 CPU 频率计算，因此新缓存键包含默认 dtype。
- `apply_rotary_pos_emb`：`[None,offset:offset+S,None,:]` 后在维度 3
  `repeat_interleave(2,3)`，顺序是 `[a,a,b,b,...]`，不是把整行复制两遍。
  原广播表为 `[1,S,1,d]`。底层 clone/copy 是 repeat 的实现细节，需由实际 Trace 验证。
- `rotate_every_two`：取偶数/奇数列，`stack((-x2,x1),axis=-1).flatten(-2)`。
  新实现逐句保留，并保留 `(x*cos)+(rotated*sin)` 的两次乘法及一次加法顺序。
- Attention 在 QKV split 后、permute/KV 拼接前处理 `[B,S,H,D]` 的 Q/K；
  Q/K 用同一个 sincos、offset、序列长度和有效维度。
- `rotary_dim` 有值时只旋转前面的切片，再与未旋转部分 cat；无值时旋转整个 head。
  新实现不改该分支。有效维度要求正偶数，安装使用现有配置的 rotary_dim/head_dim。
  本实验覆盖有效配置 `rotary_dim <= head_dim`；超出 head 的配置不扩展支持范围。
- prefill：offset=0，L=S。带 past 的 decode/chunk：offset=past_key.shape[-2]，
  L=offset+S。新表取相同范围，batch/head 只广播，不进入位置计算。
- 表与层权重、输入、层号和 Q/K 内容无关；同一模型、同维度、同设备、同 dtype 参数
  可以共享。不同维度/设备/输入 dtype/默认 dtype 使用不同条目；不同模型有不同字典。

## 缓存结构和生命周期

`ExpandedRopeTables` 替换原表提供者，通过原 installer 的可选 `table_type` 参数接入。
旧入口默认仍为 `RopeTables`；`RopeSolution.install_tables` 是构造期选择点。
`rope_expanded.Solution` 继承旧组合入口，只替换表安装器，SDPA 的安装及 generate 不变。
模型的 forward 被实例绑定，只有其私有 globals 中的 fixed/apply 被替换，不修改全局模型函数。

每条缓存键为 `(effective_dim, device, input_dtype, default_dtype)`；10000 基数和输出 FP32
是固定实现参数。输入 FP16/BF16 时仍与原实现一样使用 FP32 表和原有类型提升，不做隐式
表精度转换。FP16/BF16 仅做局部 RoPE 测试，现有 Attention core 的 FP32 限制不变。

初始化按模型最大位置数（medium=1024）准备 FP32 `[capacity,d]` sin/cos，stride `(d,1)`。
原始半宽表只作临时构建输入，不长期保留。Q/K 返回同一缓存的切片，后续广播索引也是 view；
没有每层 repeat/clone/copy。warm lookup 有字典查找、两个位置 slice 和两个广播 view。
单位置切片的 singleton stride 可以与旧张量不同，但元素顺序/算术不变。

缺键（包括模型 `.to()` 后的新 device/dtype）时按当前设备构建；容量不足取
`max(requested, initial_capacity, old_capacity*2)`，按原公式构建并展开，然后把旧前缀
逐元素复制到新表，保证已消费位置不会被扩容重算替换。旧 view 仍有效，直至引用释放。
冷构建/扩容会有 sin/cos、repeat、分配、CPU→设备外积传输及增长前缀 copy 开销；正常
四负载应在预备的 1024 范围内。增长能力不放宽 Attention 自身 causal mask 的长度限制。

缓存由 solution/model forward 的实例引用持有，reset 不清理输入无关表；不进入 state_dict。
迁移后旧设备条目不会自动搬运或自动删除（区别于注册 buffer）；可显式
`solution.rope_tables.clear()` 释放，再在正式计时前预热重建。
默认 dtype 改变使用新键；该变更也应发生在初始化/计时外。
不支持在模型 forward 并发执行时同时 clear/迁移；沿用当前顺序生成生命周期。

medium d=48,L=1024 时，原 sin+cos 共 196608 B，新表共 393216 B（384 KiB），
与层数/B 无关；比原缓存增加 196608 B。多设备/多 dtype 条目分别占用。

## 操作链和理论数量

旧：半宽缓存 lookup → offset slice/广播 → Q sin/cos 各 repeat → 原旋转和 mul/add；
K 同样执行。新：初始化一次 sin/cos 全表 repeat → lookup → offset slice/广播 view →
相同旋转和 mul/add。部分 rotary 的 cat、rotate 的 stack/flatten 以及全部后续计算不变。

27 层、一次 forward 的 Q/K × sin/cos × 27 = 108 次 repeat 展开。
若当前 HIP 每次展开对应一个实际 copy kernel，暖缓存理论减少 108 个设备 kernel，
对应 launch 的变化仍需实测，不能把 ATen 次数直接当 kernel 数。8-token 窗口含一次
prefill、7次 decode，在相同条件下理论减少 864 次重复展开。新表构建只在初始化或 miss/growth。
已有报告的 0.393 ms 设备时间和 8.053 ms incoming bubble 是旧 Trace 的观察值；
8.053 ms 不是可直接回收时间，不能推算无 Profiler 加速比。

## 本地检查记录

2026-10-30，macOS CPU，Torch 2.1.2，HIP=None，单线程：

```bash
cd /Users/hualaiwu/.codex/worktrees/rope-expanded-cache/progen2_contest
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_expanded.py
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_cache.py --strict-output
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_rope_sdpa.py --backend math
/Users/hualaiwu/.conda/envs/fusion/bin/python tools/check_precision_diagnostics.py
git diff --check
```

新增测试：360 组 table/RoPE、42 次 FP32 Math SDPA forward，2282 次严格比较；
全部 torch.equal，max_abs=0，max_rel=0（相对分母 `max(abs(ref),1e-12)`）。
包含 B1/B8、S=1/2/3/5/17、offset=0/2/7/8、连续/非连续、d=2/4/8/48/96、
初建/连续增长/前缀保持/清空重建、Q/K与两层共享、实例隔离、默认 dtype 分离、
FP32/FP16/BF16 局部 RoPE、部分/全 head 旋转、prefill/decode/chunk/fresh request。
FP32 Attention 逐阶段及最终投影均严格相等；局部低精度 RoPE 输出仍与原版类型相同。
独立 Trace 包装后的 peer forward 也参与严格比较。
CPU Profiler 的单次原始 RoPE 有 2 次 repeat，新暖缓存有 0 次；这不是 GPU kernel 证据。

旧 RoPE 严格测试、旧组合 40 次 forward、精度工具 6 项测试以及原 Profiler 20 项编排测试通过。精度工具首次运行因
worktree `.cache` 写权限受限失败，获准本地写权限后重跑通过；没有数值失败被忽略。
完整模型 logits、最终生成 token、一致率及真实 DCU dtype/device 组合均待验。
`--device cuda:0` 可执行新增张量测试，但完整 Attention 的独立 HIP 投影可能非逐位可重复；
如失败需记录阶段及基线重复性，不得直接放宽严格断言。

## logits 工具来源

从 `bcda80ae3027d5a177476cbc3586f386bbf147e5` 独立检出该提交仅有的三个文件：
`tools/diagnose_precision.py`、`tools/check_precision_diagnostics.py`、
`docs/PRECISION_DIAGNOSTICS.md`；未 merge。逐 token 全词表 logits、Top1/Top2 margin、
Top10、自由生成与共享 FP32 历史、每样本首次分歧均复用原实现。
本轮只补充可选 `--reference`、每位置 `torch_equal`/max_relative_error 及相关断言。
无 token 分歧时也保留每位置 logits 误差；原始 captures 可以重算比较。

## 后续服务器同步和数值验收（本轮不运行）

先按后续授权推送本分支；本轮未推送，以下 pull 不能获得尚未发布的本地提交。
如果服务器有未提交修改或拉取失败，按输出处理，不 reset/stash/覆盖。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-expanded-cache
git pull --ff-only origin feat/rope-expanded-cache
git status
git rev-parse HEAD
ls -lh rope_expanded/core.py rope_expanded/solution.py tools/check_rope_expanded.py tools/diagnose_precision.py tools/profile_rope_expanded.py
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
python tools/check_rope_expanded.py --device cuda:0
# 两次均默认四负载完整生成，top-k=10，不计时；各自用独立进程
python -u tools/diagnose_precision.py --submission rope_expanded --reference baseline --top-k 10 --device cuda:0
python -u tools/diagnose_precision.py --submission rope_expanded --reference rope_sdpa --top-k 10 --device cuda:0
# 分别填入上面两次打印的确切目录，绝不选最新旧目录
python tools/check_precision_diagnostics.py /本轮baseline对照实际目录
python tools/check_precision_diagnostics.py /本轮rope_sdpa对照实际目录
```

每负载要求 same=total、consistency_rate=1；同时检查 reference 对公开参考的 same。
逐样本 first_divergence 保留 Top10、margin、logits，topk_comparison 对生成相同但 logits
不同的情况同样报告；`torch_equal`、绝对/相对误差与最终 token 一致率分开验收。
保存 capture、所有 JSON、环境、模型权重哈希、完整提交和终端日志。

## 后续 Trace 验收

下面每次输出独立目录，默认先 B8 单负载8 Token；
B1 可把 load 改为 load1_b1_l32_g256，必要时再扩窗口，不能混合窗口口径。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-expanded-cache
git pull --ff-only origin feat/rope-expanded-cache
git rev-parse HEAD
ls -lh tools/profile_inference.py tools/profile_rope_expanded.py tools/analyze_launch_overhead.py rope_expanded/solution.py
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
# 未增加细粒度 RoPE 标注的同配置主对照
python -u tools/profile_inference.py --submission rope_sdpa --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --measure-unprofiled --trace
python -u tools/profile_inference.py --submission rope_expanded --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --measure-unprofiled --trace
# 独立诊断入口，原 profiler/归属算法未修改；仅在各 RoPE apply 外标 rope.apply
python -u tools/profile_rope_expanded.py --submission rope_sdpa --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --trace
python -u tools/profile_rope_expanded.py --submission rope_expanded --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda --no-module-scopes --trace
# 对四个确切 trace 分别运行，输出目录必须全新；此工具不推断 RoPE 语义
python tools/analyze_launch_overhead.py /本轮实际目录/load2_b8_l32_g256.trace.json --output /本轮实际目录/launch-analysis
```

记录主对照 kernel 活动数、白名单 host launch API 数、memcpy 方向/大小与 H2D 数。
对标注对照，在 Perfetto/Chrome Trace 沿 `contest_generate` → 同线程 `rope.apply` →
CPU ATen/runtime → 唯一 correlation → `cat=kernel` 逐条核对：

1. 两种版本每次 forward 应有 54 个 rope.apply，8 Token 共432个；区分首次长输入和后续
   长度1的调用（或增加独立根模型阶段标注；不得按 GPU 时间猜测 prefill/decode）。
2. 旧 repeat 下实际 copy kernels 数、RoPE 全部 kernel 数与新版本同窗口对应数；
   用 CPU 范围判断 repeat 与 rotation/乘加的角色，不能仅按 kernel 名猜测。
   runtime External id→唯一 CPU op/父链，设备 correlation→唯一 runtime；歧义/缺失标 partial。
3. GPU busy 为同设备全部 stream 的 kernel 区间并集，另列含 memcpy/memset 的并集；
   idle 为 contest_generate 观察窗减并集，不是硬件利用率。
4. 对已关联 RoPE 活动报告其相邻设备活动的 gap，先区分同 stream 邻居与全设备空档，
   全设备有其他 stream 活动时不能称 GPU idle。报告样本数、分布和覆盖率。
5. API进入相关差值分别保存 `api.start - previous_activity.end` 和
   `kernel.start - api.start`，再保存 `kernel.start - api.end`；保留负值，
   不能称纯排队延迟或把 API scope 墙钟当 CPU 消耗。
6. 暖缓存窗口期望无展开、无新增 H2D。冷初始化/扩容的传输不在暖窗口，需另作诊断；
   不能据暖窗口没有 H2D 声称整个生命周期无传输。

标注本身有开销，只在同标注配置间比较；主对照和标注对照的 idle 不混算。
如果实际设备元数据不足以唯一关联，保留 unavailable/partial，不补全理论数。
需要模块守恒检查时，用原 `profile_inference.py` 加 `--module-scopes --module-report`
另作同配置对照，再 `python tools/check_profile_accounting.py /本轮确切目录`；
通过只说明已捕获数据守恒。此步骤不修改原 correlation 或范围排除规则。

## 后续无 Profiler Benchmark

另开 shell 时先重复完整同步段和环境变量。三入口同提交、同权重/输入、同 DCU 空闲环境、
同 Torch/HIP/线程/精度策略，使用原脚本 warmup=3、repeat=5，默认四负载。
下面两轮反转顺序用于观察顺序漂移；每组独立进程，不挑最优值拼接。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/rope-expanded-cache
git pull --ff-only origin feat/rope-expanded-cache
git rev-parse HEAD
ls -lh tools/benchmark_inference.py rope_sdpa/solution.py rope_expanded/solution.py
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
mkdir -p data/rope-expanded-bench
BENCH_ROOT=$(mktemp -d "$PWD/data/rope-expanded-bench/pair.XXXXXX")
printf '%s\n' "$BENCH_ROOT"
for version in baseline rope_sdpa rope_expanded; do
  python -u tools/benchmark_inference.py --submission "$version" --warmup 3 --repeat 5 --output-root "$BENCH_ROOT/round1-$version" || break
done
# 第一轮全部成功后执行第二轮；失败先检查实际日志，不继续混合不完整记录
for version in rope_expanded rope_sdpa baseline; do
  python -u tools/benchmark_inference.py --submission "$version" --warmup 3 --repeat 5 --output-root "$BENCH_ROOT/round2-$version" || break
done
```

保存每次原始 `result.json`；每负载5个 `time_s`、same/total/consistency_rate/exact_match
全部列出，计算 mean、stdev、min/max 和该负载5次总耗时，另汇总所有负载总耗时。
一致率必须每次100%，不能仅比较平均一致率。下面为只读离线汇总，不导入 Torch：

```bash
python - "$BENCH_ROOT" <<'PYBENCH'
import json, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
commits = set()
for round_id in (1, 2):
    for version in ('baseline', 'rope_sdpa', 'rope_expanded'):
        paths = list((root / f'round{round_id}-{version}').glob('*/result.json'))
        assert len(paths) == 1, paths
        data = json.loads(paths[0].read_text())
        assert data['status'] == 'completed'
        assert data['warmup_per_load'] == 3 and data['repeat_per_load'] == 5
        commits.add(data['git_commit'])
        expected = {x['id']: x for x in json.loads(Path('public_test_data/public_cases.json').read_text())['loads']}
        assert len(data['loads']) == 4 and {x['load_id'] for x in data['loads']} == set(expected)
        total_s = 0
        for load in data['loads']:
            runs = load['runs']; case = expected[load['load_id']]
            assert len(runs) == 5
            assert all(x['same'] == x['total'] == case['batch_size'] * case['new_tokens'] and x['exact_match'] and x['consistency_rate'] == 1 for x in runs)
            times = [x['time_s'] for x in runs]; total_s += sum(times)
            print(round_id, version, load['load_id'], 'runs=', runs,
                  'mean=', statistics.mean(times), 'stdev=', statistics.stdev(times),
                  'min=', min(times), 'max=', max(times), 'sum=', sum(times))
        print(round_id, version, 'all_loads_sum_s=', total_s)
assert len(commits) == 1, commits
PYBENCH
```

本地数值检查、真实 Trace、离线 accounting、完整 logits/生成一致率和无 Profiler
Benchmark 是五种不同证据。本轮只完成第一种及工具的本地验证，不宣称 DCU 加速。
