#!/usr/bin/env bash
# Usage: bash .../run_two_abba.sh EXPECTED_FULL_HEAD ABSOLUTE_NFS_PARENT
# Operator must first confirm an exclusive, idle DCU window. No retries/deletions.
set -euo pipefail
# Background jobs have their own process groups so signals also stop Python/tee.
set -m
SESSION= STAGE=arguments ACTIVE_PID= ARCHIVE_ATTEMPTED=0
EXPECTED_HEAD=${1-} PARENT=${2-}

job() {
    "$@" &
    ACTIVE_PID=$!
    local rc
    if wait "$ACTIVE_PID"; then rc=0; else rc=$?; fi
    ACTIVE_PID=
    return "$rc"
}
signal_exit() {
    local rc=$1
    STAGE="interrupted:$STAGE"
    if [[ -n $ACTIVE_PID ]]; then
        kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || true
        wait "$ACTIVE_PID" 2>/dev/null || true
        ACTIVE_PID=
    fi
    exit "$rc"
}
archive() {
    local arc="$PARENT/$(basename "$SESSION")-$1.tar.gz"
    local tar_rc read_rc=125 hash_rc=125 verify_rc=125
    ARCHIVE_ATTEMPTED=1
    # State and digest are siblings of SESSION, deliberately outside the archive.
    if job bash -c 'set -C; tar -czf - -C "$1" "$2" > "$3"' _ "$PARENT" "$(basename "$SESSION")" "$arc" 2> "$arc.tar.stderr"; then tar_rc=0; else tar_rc=$?; fi
    if (( tar_rc == 0 )); then
        if job tar -tzf "$arc" > "$arc.members.txt" 2> "$arc.read.stderr"; then read_rc=0; else read_rc=$?; fi
        if (( read_rc == 0 )); then
            if job bash -c 'set -C; sha256sum "$1" > "$1.sha256"' _ "$arc" 2> "$arc.hash.stderr"; then hash_rc=0; else hash_rc=$?; fi
            if (( hash_rc == 0 )); then
                if job sha256sum -c "$arc.sha256" > "$arc.hash-check.txt" 2>&1; then verify_rc=0; else verify_rc=$?; fi
            fi
        fi
    fi
    printf 'ARCHIVE=%s\nTAR_RC=%s\nREAD_RC=%s\nHASH_RC=%s\nHASH_VERIFY_RC=%s\n' "$arc" "$tar_rc" "$read_rc" "$hash_rc" "$verify_rc" > "$arc.archive-status.txt"
    (( tar_rc == 0 && read_rc == 0 && hash_rc == 0 && verify_rc == 0 ))
}
finish() {
    local rc=$? head
    trap - EXIT
    set +e
    head=$(git rev-parse HEAD 2>/dev/null)
    if [[ -z $SESSION || ! -d $SESSION ]]; then
        printf 'FINAL_RC=%s STAGE=%s ACTUAL_HEAD=%s PARENT=%s\nEVIDENCE_DIRECTORY_NOT_CREATED; no archive claimed.\n' "$rc" "$STAGE" "$head" "$PARENT" >&2
        return
    fi
    # Written before emergency archival; no self-hash or repeated compression.
    printf 'FINAL_RC=%s\nSTAGE=%s\nACTUAL_HEAD=%s\nEXPECTED_HEAD=%s\nSESSION=%s\n' "$rc" "$STAGE" "$head" "$EXPECTED_HEAD" "$SESSION" > "$SESSION.final-status.txt"
    if (( rc != 0 && ARCHIVE_ATTEMPTED == 0 )); then
        archive failure
        printf 'EMERGENCY_ARCHIVE_RC=%s\n' "$?" >> "$SESSION.final-status.txt"
    fi
    printf 'FINAL_RC=%s STAGE=%s EXACT_SESSION=%s\n' "$rc" "$STAGE" "$SESSION" >&2
}
trap finish EXIT
trap 'signal_exit 130' INT
trap 'signal_exit 143' TERM
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
CHECKS="$SCRIPT_DIR/execution_checks.py"
[[ $EXPECTED_HEAD =~ ^[0-9a-f]{40}$ && $PARENT = /* ]]
STAGE=storage
# No persistent log can be promised before storage is verified and SESSION exists.
STORAGE=$(python -I "$CHECKS" storage "$PARENT")
PARENT=$(python -I -c 'import json,sys; print(json.loads(sys.argv[1])["parent"])' "$STORAGE")
SESSION=$(mktemp -d "$PARENT/abba-two-XXXXXXXX")
printf '%s\n' "$STORAGE" > "$SESSION/storage.json"
printf 'EXACT_SESSION=%s\nEXPECTED_HEAD=%s\n' "$SESSION" "$EXPECTED_HEAD" > "$SESSION/execution-summary.txt"
echo "EXACT_SESSION=$SESSION"
STAGE=git-preflight
job python -I "$CHECKS" git "$EXPECTED_HEAD" "$SESSION/git-identity.json" > "$SESSION/git-preflight.log" 2>&1
STAGE=device-preflight
job python -I "$CHECKS" device "$SESSION" > "$SESSION/device-preflight.log" 2>&1
STAGE=contract-check
job python tools/check_graph_ablation.py > "$SESSION/local-contract-check.log" 2>&1
for VARIANT in revive_double_add no_joint; do
    ARCHIVE_ATTEMPTED=0
    STAGE="$VARIANT:identity"
    job python -I "$CHECKS" git "$EXPECTED_HEAD" "$SESSION/$VARIANT.git-identity.json" > "$SESSION/$VARIANT.git-preflight.log" 2>&1
    RUN="$SESSION/$VARIANT"
    STAGE="$VARIANT:run"
    # Subshell stays in its job's process group; pipe statuses saved immediately.
    (
        set +m
        set +e
        python -u tools/run_graph_ablation.py --phase abba --variant "$VARIANT" --out "$RUN" 2>&1 | tee "${RUN}.log"
        PIPE_RC=("${PIPESTATUS[@]}")
        printf 'RUN_RC=%s\nTEE_RC=%s\n' "${PIPE_RC[0]}" "${PIPE_RC[1]}" > "${RUN}.exit-codes.txt"
        (( PIPE_RC[0] == 0 && PIPE_RC[1] == 0 ))
    ) &
    ACTIVE_PID=$!
    if wait "$ACTIVE_PID"; then PIPELINE_RC=0; else PIPELINE_RC=$?; fi
    ACTIVE_PID=
    STAGE="$VARIANT:review"
    if job python tools/review_graph_ablation.py "$RUN" > "${RUN}.offline-review.json" 2> "${RUN}.offline-review.stderr"; then REVIEW_RC=0; else REVIEW_RC=$?; fi
    STAGE="$VARIANT:complete"
    if job python -I "$CHECKS" complete "$RUN" "$VARIANT" > "${RUN}.complete.log" 2>&1; then COMPLETE_RC=0; else COMPLETE_RC=$?; fi
    printf 'PIPELINE_RC=%s\nREVIEW_RC=%s\nCOMPLETE_RC=%s\n' "$PIPELINE_RC" "$REVIEW_RC" "$COMPLETE_RC" >> "${RUN}.exit-codes.txt"
    STAGE="$VARIANT:archive"
    archive "$VARIANT"
    if (( PIPELINE_RC != 0 || REVIEW_RC != 0 || COMPLETE_RC != 0 )); then
        if (( PIPELINE_RC != 0 )); then STAGE="$VARIANT:run-or-tee-failed"
        elif (( REVIEW_RC != 0 )); then STAGE="$VARIANT:review-failed"
        else STAGE="$VARIANT:complete-failed"; fi
        exit 1
    fi
    STAGE="$VARIANT:post-archive-identity"
    # Any identity failure here gets a new failure snapshot, never archive overwrite.
    ARCHIVE_ATTEMPTED=0
    job python -I "$CHECKS" git "$EXPECTED_HEAD" "$SESSION.$VARIANT.post-identity.json" > "$SESSION.$VARIANT.post-identity.log" 2>&1
    ARCHIVE_ATTEMPTED=1
done
STAGE=completed
