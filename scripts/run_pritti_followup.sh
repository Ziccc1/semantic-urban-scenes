#!/usr/bin/env bash
# Serial local run. A completed cohort is not submitted again when resuming.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
out=$(realpath "${1:?Follow-up output directory required}")
pilot=$(realpath "${2:?Sampling directory required}")
py="$(dirname "$repo")/env/bin/python3.9"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PRITTI_CANDIDATE_SEEDS=3
test -f "$out/primary.json" && test -f "$out/screen-437.json" || exit 2
exec 8>"$out/queue.lock"
flock -n 8 || exit 3
echo "$$" >"$out/queue.pid"
state() {
    echo "$1" >"$out/status.tmp"
    mv "$out/status.tmp" "$out/status"
    printf '%s\t%s\n' "$(date -Iseconds)" "$1" | tee -a "$out/timeline.log"
}
report() {
    /usr/bin/python3 -B scripts/pritti_progress.py "$out" "$pilot"
}
trap 'state "interrupted"; exit 130' INT TERM
trap 'state "failed (line $LINENO)"' ERR
watch_pid=
finish() {
    if [[ -n "$watch_pid" ]]; then kill "$watch_pid" 2>/dev/null || true; fi
    report || true
}
trap finish EXIT
state waiting_for_pilot
(while true; do report || true; sleep 60; done) &
watch_pid=$!
# Match the specific sampling command, not unrelated Python or WSL jobs.
while pgrep -f "[r]un_diffusion.py.*$(basename "$pilot")/samples_cache" >/dev/null; do
    sleep 10
done
if grep -q 'Generated 100 samples in ' "$pilot/run.log"; then
    state verifying_pilot
    /usr/bin/python3 -B scripts/pritti_followup.py pilot "$pilot" >"$out/verify-pilot.log" 2>&1 || echo "Check verify-pilot.log" >&2
fi
for stage in primary repeats; do
    if [[ ! -f "$out/$stage-summary.json" ]]; then
        state "$stage"
        bash methods/pritti/run_feedback.sh "$out/rollouts" --manifest "$out/$stage.json" >>"$out/$stage.log" 2>&1
        state "audit_$stage"
        "$py" -B scripts/pritti_followup.py "$stage" "$out" >>"$out/$stage.log" 2>&1
    fi
done
state screen
bash methods/pritti/run_feedback.sh "$out/screen" --manifest "$out/screen-437.json" >>"$out/screen.log" 2>&1
state audit_screen
"$py" -B methods/pritti/feedback_evaluation.py screen "$out/screen" "$out/screen-summary" >>"$out/screen.log" 2>&1
"$py" -B methods/pritti/feedback_evaluation.py pool "$out/screen" "$out/fixed-pool" >>"$out/screen.log" 2>&1
/usr/bin/python3 -B -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["screened"]==437 and s["paired_fixed_nine"]==s["triggered"]' "$out/screen-summary/summary.json"
state complete
