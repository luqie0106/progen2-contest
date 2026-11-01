#!/usr/bin/env bash
# Run the six component-quantization configurations sequentially.
#
# One short command replaces six long pasted lines, which is what kept breaking:
#
#   bash tools/run_quant_suite.sh                # all six, in priority order
#   bash tools/run_quant_suite.sh linear-bf16    # one specific config
#   WARMUP=1 REPEAT=1 bash tools/run_quant_suite.sh linear-bf16   # quick check
#
# Results land in $OUT (default /root/run/q/<name>/<timestamp>/result.json).
# A configuration that already produced a result.json is skipped, so the script
# can be re-run after an interruption without repeating finished work.
set -u

cd "$(dirname "$0")/.." || exit 1

OUT="${OUT:-/root/run/q}"
WARMUP="${WARMUP:-2}"
REPEAT="${REPEAT:-3}"
LOG="${LOG:-/root/bench2.log}"

# name              scope   dtype
SUITE=(
  "3-linear-bf16   linear bf16"
  "1-linear-fp16   linear fp16"
  "4-mlp-bf16      mlp    bf16"
  "2-mlp-fp16      mlp    fp16"
  "5-attn-fp16     attn   fp16"
  "6-attn-bf16     attn   bf16"
)

selected=("$@")

wanted() {
  [ ${#selected[@]} -eq 0 ] && return 0
  local candidate="$1" s
  for s in "${selected[@]}"; do
    [ "$s" = "$candidate" ] && return 0
  done
  return 1
}

done_already() {
  ls "$OUT/$1"/*/result.json >/dev/null 2>&1
}

mkdir -p "$OUT"

echo "output=$OUT warmup=$WARMUP repeat=$REPEAT log=$LOG"
echo "configs: ${selected[*]:-all}"

failed=0
for entry in "${SUITE[@]}"; do
  read -r name scope dtype <<< "$entry"
  wanted "$name" || continue
  if done_already "$name"; then
    echo "===== SKIP $name (result.json already present) ====="
    continue
  fi
  echo ""
  echo "===== $name : scope=$scope dtype=$dtype ====="
  PROGEN_QUANT_SCOPE="$scope" PROGEN_QUANT_DTYPE="$dtype" \
    python -u tools/benchmark_inference.py --submission quant_components \
      --warmup "$WARMUP" --repeat "$REPEAT" --output-root "$OUT/$name" \
    2>&1 | tee -a "$LOG"
  status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    echo "===== FAILED $name (exit $status); stopping ====="
    failed=1
    break
  fi
done

echo ""
echo "===== summary ====="
python - "$OUT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for config in sorted(p for p in root.iterdir() if p.is_dir()):
    if config.name.startswith("smoke"):
        continue
    for result in sorted(config.glob("*/result.json")):
        data = json.loads(result.read_text())
        if data.get("status") != "completed":
            continue
        for load in data["loads"]:
            runs = load["runs"]
            if not runs:
                continue
            avg = sum(r["time_s"] for r in runs) / len(runs)
            acc = min(r["consistency_rate"] for r in runs) * 100
            rows.append((config.name, load["load_id"], avg, acc))
        break  # one result directory per config is enough

if not rows:
    print("no completed result.json found")
    raise SystemExit(0)

print("%-16s %-20s %10s %8s" % ("config", "load", "avg_s", "acc"))
last = None
for name, load, avg, acc in rows:
    if last is not None and name != last:
        print("")
    last = name
    print("%-16s %-20s %10.4f %7.2f%%" % (name, load, avg, acc))
PY

exit "$failed"
