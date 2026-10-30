#!/usr/bin/env bash
# Existing profiler only; no source changes. Run in the DCU repository root.
set -euo pipefail
test "$(git branch --show-current)" = feat/mlp-optimization
mkdir -p data
run=$(mktemp -d "$PWD/data/gelu-overhead-pair.XXXXXX")
echo "Results: $run"
git rev-parse HEAD > "$run/commit.txt"
git status --short --branch > "$run/git-status.txt"
# Balance the order of the four activity/variant configurations.
jobs=(cpu:eager cpu:custom-gelu cpu+cuda:eager cpu+cuda:custom-gelu)
for round in forward reverse; do
    indices=(0 1 2 3)
    if [[ "$round" == reverse ]]; then indices=(3 2 1 0); fi
    for i in "${indices[@]}"; do
        activity=${jobs[$i]%%:*}
        variant=${jobs[$i]#*:}
        folder="$run/$round/$activity/$variant"
        mkdir -p "$folder"
        date -u > "$folder/started.txt"
        ps aux > "$folder/processes.txt"
        PROGEN_MLP_VARIANT="$variant" PROGEN_MLP_DTYPE=float32 \
        TRITON_CACHE_DIR="$folder/cache/triton" \
        python -u tools/profile_inference.py --submission mlp_fusion \
            --load load1_b1_l32_g256 --load load2_b8_l32_g256 \
            --profile-tokens 8 --no-module-scopes --measure-unprofiled \
            --activities "$activity" --trace --output-root "$folder/profile" \
            2>&1 | tee "$folder/profile.log"
    done
done
echo "Completed: $run"
