#!/usr/bin/env bash
# Run from the isolated experiment worktree in an exclusive BW DCU window.
set -eu
cd "$(dirname "$0")/.."
base=/public/home/xdzs2026_b0651/results
mkdir -p "$base"
chmod 777 "$base"
chmod 777 "$PWD"
for source in /root/progen2-contest/progen2/checkpoints/progen2-medium/*; do
    target="progen2/checkpoints/progen2-medium/$(basename "$source")"
    if [ ! -e "$target" ]; then ln -s "$source" "$target"; fi
done
export PROGEN_DATAFLOW_NATIVE_SO=/public/home/xdzs2026_b0651/cross-module-gemm-99daa135/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so
export PROGEN_DATAFLOW_NATIVE_SHA256=a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10
out="$base/graph-cross-module-$(date +%Y%m%dT%H%M%S)"
export TRITON_CACHE_DIR="$out/triton-cache"
python tools/check_graph_cross_module.py
run_rc=0
python tools/run_graph_cross_module.py --out "$out" || run_rc=$?
if [ "$run_rc" -eq 0 ]; then
    python tools/check_graph_cross_module.py "$out"
fi
cat "$out/review.json"
ls -lh "$out.tar"
printf 'Evidence: %s.tar\n' "$out"
exit "$run_rc"
