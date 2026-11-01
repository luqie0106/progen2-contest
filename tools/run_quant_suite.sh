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
# Only completed results with matching sources, parameters and runtime are reused.
# DEVICE defaults to cuda:0. Unconfirmed runtime identity always forces a fresh run.
set -u

cd "$(dirname "$0")/.." || exit 1

OUT="${OUT:-/root/run/q}"
WARMUP="${WARMUP:-2}"
REPEAT="${REPEAT:-3}"
LOG="${LOG:-/root/bench2.log}"
DEVICE="${DEVICE:-cuda:0}"

# name              scope   dtype
SUITE=(
  "3-linear-bf16   linear bf16"
  "1-linear-fp16   linear fp16"
  "4-mlp-bf16      mlp    bf16"
  "2-mlp-fp16      mlp    fp16"
  "5-attn-fp16     attn   fp16"
  "6-attn-bf16     attn   bf16"
)

selected=()
for arg in "$@"; do
  matched=0
  for entry in "${SUITE[@]}"; do
    read -r name scope dtype <<< "$entry"
    if [ "$arg" = "$name" ] || [ "$arg" = "${name#*-}" ]; then
      selected+=("$name")
      matched=1
      break
    fi
  done
  if [ "$matched" -eq 0 ]; then
    echo "Unknown configuration: $arg" >&2
    exit 2
  fi
done

wanted() {
  [ ${#selected[@]} -eq 0 ] && return 0
  local candidate="$1" s
  for s in "${selected[@]}"; do
    [ "$s" = "$candidate" ] && return 0
  done
  return 1
}

mkdir -p "$OUT"

echo "output=$OUT warmup=$WARMUP repeat=$REPEAT log=$LOG"
echo "configs: ${selected[*]:-all}"

manifest=$(mktemp) || exit 1
runtime_snapshot=$(mktemp) || exit 1
trap 'rm -f "$manifest" "$runtime_snapshot"' EXIT
failed=0
for entry in "${SUITE[@]}"; do
  read -r name scope dtype <<< "$entry"
  wanted "$name" || continue
  identity=$(python tools/quant_suite_results.py identity "$scope" "$dtype" "$WARMUP" "$REPEAT" "$DEVICE" "$runtime_snapshot") || exit 1
  printf '%s %s\n' "$name" "$identity" >> "$manifest"
  if python tools/quant_suite_results.py find "$OUT/$name" "$identity" >/dev/null; then
    echo "===== SKIP $name (matching completed experiment) ====="
    continue
  fi
  echo ""
  echo "===== $name : scope=$scope dtype=$dtype ====="
  QUANT_SUITE_RUNTIME_FILE="$runtime_snapshot" QUANT_SUITE_ID="$identity" PROGEN_QUANT_SCOPE="$scope" PROGEN_QUANT_DTYPE="$dtype" \
    python -u tools/benchmark_inference.py --submission quant_components \
      --device "$DEVICE" --warmup "$WARMUP" --repeat "$REPEAT" --output-root "$OUT/$name" \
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
python tools/quant_suite_results.py summary "$OUT" "$manifest" || failed=1

exit "$failed"
