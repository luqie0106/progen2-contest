#!/usr/bin/env bash
# Run only in the new isolated checkout; source workspace is read-only.
set -euo pipefail
SOURCE=${1:?existing premerge workspace required}
OUT=${2:?new NFS output directory required}
cd "$(dirname "$0")/.."
test ! -e "$OUT"
mkdir -p "$OUT"
chmod 777 "$(dirname "$OUT")" "$OUT"
# Bootstrap errors are preserved alongside the orchestration evidence.
exec 3>&1 4>&2
exec > >(tee "$OUT/launch.log") 2>&1
LOG_PID=$!
finish() {
    local code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$OUT/launch-exit-code.txt"
    exec 1>&3 2>&4
    wait "$LOG_PID"
    local name
    name=$(basename "$OUT")
    # Set saved member permissions before packing; do not follow model symlinks.
    find "$OUT" -type d -exec chmod 777 {} +
    find "$OUT" -type f -exec chmod 777 {} +
    tar --exclude="$name/cache" --exclude="$name/tmp" --exclude="$name/evidence.tar.gz" --exclude="$name/evidence.tar" \
        -cf "$OUT.tar" -C "$(dirname "$OUT")" "$name"
    chmod 777 "$OUT.tar"
    echo "EVIDENCE=$OUT.tar"
    exit "$code"
}
trap finish EXIT
case "$(realpath "$OUT")" in
    /public/home/xdzs2026_b0651/results/*) ;;
    *) echo 'Output must be in persistent NFS results'; exit 1 ;;
esac
git status --short
git branch --show-current
git rev-parse HEAD
ls -lh tools/run_decode_profile_current.py tools/decode_profile_current.py tools/run_graph_dataflow.py
# Reuse weights without modifying tracked model code/config or the source workspace.
for asset in "$SOURCE"/progen2/checkpoints/progen2-medium/*; do
    target="progen2/checkpoints/progen2-medium/$(basename "$asset")"
    if [ ! -e "$target" ]; then ln -s "$(realpath "$asset")" "$target"; fi
done
export DECODE_PROFILE_NATIVE_SO=${DECODE_PROFILE_NATIVE_SO:-${TORCH_EXTENSIONS_DIR:-$SOURCE/.cache/torch_extensions}/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so}
test -f "$DECODE_PROFILE_NATIVE_SO"
# Use a private NFS cache, seeded from existing Triton artifacts when present.
TRITON_SEED=${TRITON_CACHE_DIR:-$HOME/.triton/cache}
mkdir -p "$OUT/cache/triton" "$OUT/tmp"
if [ -d "$TRITON_SEED" ]; then cp -a "$TRITON_SEED/." "$OUT/cache/triton/"; fi
export TRITON_CACHE_DIR="$OUT/cache/triton"
export TMPDIR="$OUT/tmp"
# Native extension is loaded directly; no Torch extension JIT build is performed.
python -u tools/run_decode_profile_current.py --out "$OUT/evidence"
