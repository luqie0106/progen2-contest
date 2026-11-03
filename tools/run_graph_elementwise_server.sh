#!/usr/bin/env bash
# Run from the isolated experiment worktree in an exclusive BW DCU window.
# Uses the same DCU toolchain/runtime as the graph_dataflow premerge run;
# the native extension is reused from TORCH_EXTENSIONS_DIR when that variable
# is already exported by the operator, otherwise load_native() rebuilds the
# frozen mlp_native/native.cpp (deterministic module name).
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
out="$base/graph-elementwise-$(date +%Y%m%dT%H%M%S)"
export TRITON_CACHE_DIR="$out/triton-cache"
python tools/check_graph_elementwise.py
run_rc=0
python tools/run_graph_elementwise.py --out "$out" || run_rc=$?
if [ "$run_rc" -eq 0 ]; then
    python tools/check_graph_elementwise.py "$out"
fi
cat "$out/review.json"
ls -lh "$out.tar"
printf 'Evidence: %s.tar\n' "$out"
exit "$run_rc"
