#!/usr/bin/env bash
# Official-test ABBA: run the unchanged run_public_test.sh on two submission trees in order A B B A.
# A = submission/ of origin/main, B = submission/ of ${B_BRANCH:-origin/exp/prefill-graph}, both exported with
# git archive into a fresh run directory. Each run is one official process (warmup 1, timed 1 per
# load); JSON and log per run; summary prints per-load means, mirrors and the sum of means.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
RUN=/public/home/xdzs2026_b0651/results/official-abba-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN"
git fetch -q origin
A_REF=$(git rev-parse origin/main)
B_REF=$(git rev-parse "${B_BRANCH:-origin/exp/prefill-graph}")
for arm in A B; do
  ref=$([ $arm = A ] && echo "$A_REF" || echo "$B_REF")
  mkdir -p "$RUN/$arm"
  git archive "$ref" submission | tar -x -C "$RUN/$arm"
  rm -rf "$RUN/$arm/submission/evidence"
  echo "$arm $ref $(tail -1 "$RUN/$arm/submission/solution.py")" | tee -a "$RUN/arms.txt"
done
code=0
for stage in A1 B1 B2 A2; do
  arm=${stage:0:1}
  echo "BEGIN $stage"
  if RESULT_FILE="$RUN/$stage.json" bash run_public_test.sh "$RUN/$arm/submission" > "$RUN/$stage.log" 2>&1; then
    grep -E "time=|PASSED" "$RUN/$stage.log"
  else
    code=1; echo "FAILED $stage"; tail -20 "$RUN/$stage.log"; break
  fi
done
python - "$RUN" <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
stages = {s: json.loads((run / (s + '.json')).read_text()) for s in ('A1', 'B1', 'B2', 'A2') if (run / (s + '.json')).exists()}
if len(stages) == 4:
    ok = all(d['all_public_references_exact'] for d in stages.values())
    times = {s: {l['load_id']: l['time_s'] for l in d['loads']} for s, d in stages.items()}
    sums = {'A': 0.0, 'B': 0.0}
    for load in times['A1']:
        a = (times['A1'][load] + times['A2'][load]) / 2
        b = (times['B1'][load] + times['B2'][load]) / 2
        sums['A'] += a; sums['B'] += b
        m1 = 100 * (1 - times['B1'][load] / times['A1'][load])
        m2 = 100 * (1 - times['B2'][load] / times['A2'][load])
        print('%-20s A %.4f B %.4f  %+.2f%%  mirrors %+.2f%% / %+.2f%%' % (load, a, b, 100 * (1 - b / a), m1, m2))
    print('SUM A %.4f B %.4f  %+.2f%%  all_exact=%s' % (sums['A'], sums['B'], 100 * (1 - sums['B'] / sums['A']), ok))
    print('PER_RUN_SUM', {s: round(sum(t.values()), 4) for s, t in times.items()})
EOF
echo "$code" > "$RUN/exit-code.txt"
chmod -R 777 "$RUN"
tar -cf "$RUN.tar" -C "$(dirname "$RUN")" "$(basename "$RUN")" && chmod 777 "$RUN.tar"
echo "EVIDENCE_TAR $RUN.tar"
exit $code
