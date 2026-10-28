#!/usr/bin/env bash
# Store each complete test in a new, ignored directory, even on failure.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 1 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo 'Usage: bash run_recorded_test.sh [baseline|submission-directory]'
  exit $(( $# > 1 ? 2 : 0 ))
fi
target="${1:-submission}"
mkdir -p "${ROOT}/data/runs"
branch="$(git -C "$ROOT" branch --show-current 2>/dev/null || true)"
safe_branch="$(printf '%s' "${branch:-detached}" | LC_ALL=C tr -cs 'A-Za-z0-9._-' '-' | cut -c1-80)"
run_dir="$(mktemp -d "${ROOT}/data/runs/$(date -u +%Y%m%dT%H%M%SZ)-${safe_branch}-XXXXXXXX")"
{
  printf 'target=%s\nbranch=%s\nstarted_utc=%s\n' "$target" "$branch" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  git -C "$ROOT" rev-parse HEAD || true
  git -C "$ROOT" status --short --branch || true
} > "${run_dir}/metadata.txt"
echo "Run directory: ${run_dir}"
set +e
RESULT_FILE="${run_dir}/result.json" bash "${ROOT}/run_public_test.sh" "$target" 2>&1 | tee "${run_dir}/run.log"
status=${PIPESTATUS[0]}
set -e
printf 'exit_code=%s\nfinished_utc=%s\n' "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${run_dir}/metadata.txt"
echo "Saved run to: ${run_dir} (exit code ${status})"
exit "$status"
