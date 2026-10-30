# 正式四负载运行步骤

在DCU原HIP Python环境运行，提交/推送同步后执行；不在服务器编辑源码。

## 准备

```bash
cd /root/progen2-contest
git status
git branch --show-current
ps aux | grep -i '[p]ython'
```

确认feat/mlp-optimization、无已跟踪源码改动、无冲突实验后：

```bash
git pull --ff-only origin feat/mlp-optimization
git log -1 --oneline
ls -lh run_recorded_test.sh run_public_test.sh public_test.py mlp_fusion/solution.py
```

## 无Profiler正式入口正反序运行

只运行现有脚本并新增data下结果。相同FP32参数，baseline和custom-gelu。
模型资产保持原公共权重/Tokenizer，四负载输入和预热/计时规则保持原样。

```bash
(
set -euo pipefail
cd /root/progen2-contest
test "$(git branch --show-current)" = feat/mlp-optimization
mkdir -p data
formal_run=$(mktemp -d "$PWD/data/mlp-formal-custom-gelu.XXXXXX")
echo "Formal results: $formal_run"
git rev-parse HEAD > "$formal_run/commit.txt"
git status --short --branch > "$formal_run/git-status.txt"
printf '%s\n' \
  'candidate=custom-gelu' 'dtype=float32' 'order=A1,B1,B2,A2' \
  'entry=run_recorded_test.sh' 'warmup=1' 'repeat=1' \
  > "$formal_run/configuration.txt"
for group in A1 B1 B2 A2; do
    mkdir -p "$formal_run/$group"
    target=baseline
    if [[ "$group" == B* ]]; then target=mlp_fusion; fi
    ps aux > "$formal_run/$group/processes.txt"
    PROGEN_MLP_VARIANT=custom-gelu PROGEN_MLP_DTYPE=float32 \
    TRITON_CACHE_DIR="$formal_run/$group/cache/triton" \
    bash run_recorded_test.sh "$target" \
      2>&1 | tee "$formal_run/$group/driver.log"
    original_run=$(sed -n 's/^Run directory: //p' "$formal_run/$group/driver.log")
    test -n "$original_run"
    printf '%s\n' "$original_run" > "$formal_run/$group/source-run.txt"
    cp "$original_run/result.json" "$original_run/run.log" \
       "$original_run/metadata.txt" "$formal_run/$group/"
    python - "$formal_run/$group/result.json" <<'PY'
import json, math, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
cases = json.loads(Path('public_test_data/public_cases.json').read_text())['loads']
rows = result['loads']
assert len(rows) == len(cases) == 4, 'Expected all four workloads'
assert [r['load_id'] for r in rows] == [c['id'] for c in cases], 'Wrong workload order'
for r, c in zip(rows, cases):
    total = int(c['batch_size']) * int(c['new_tokens'])
    assert r['same'] == r['total'] == total, 'FP32 generation mismatch'
    assert math.isfinite(r['time_s']) and r['time_s'] > 0, 'Invalid time'
print('PASS: complete formal four-load record, full character agreement')
PY
done
echo "Completed formal results: $formal_run"
)
```

每个进程保持官方预热1次、测量1次；ABBA指进程顺序，不改变单进程计时。
正式入口包含原环境检查和缓存配置，其成绩不与开发Benchmark绝对耗时混算。
自定义kernel首次编译可能发生在预热，不将其扣出或加进正式时间。
外层验证只在正式脚本结束后读取JSON，不修改其计时或一致率公式。
失败保留全部目录与完整日志，先分析，不静默重试或挑选成绩。

## 回传与归档

记下本轮打印的确切目录，完成后打包，不自动选择旧轮次：

```bash
cd /root/progen2-contest
tar -czf data/mlp-formal-custom-gelu.实际后缀.tar.gz \
  --exclude='*/cache' -C data mlp-formal-custom-gelu.实际后缀
```

下载后核对4组完整JSON/log、提交、目标入口、环境及一致率，
分别展示B1/A1和B2/A2每项耗时比。若无稳定收益或精度失败，保持候选未验收状态。
Profiler结论只作机制解释，不写成正式性能成绩。
