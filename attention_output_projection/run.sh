#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
test "$(git branch --show-current)" = feat/attention-output-projection
test -z "$(git status --porcelain)"
CAPTURE=${1:?Specify the exact reviewed capture run directory}
test -f "$CAPTURE/timing/sample_inventory.json"
exec python attention_output_projection/supervise.py "$CAPTURE"
