#!/usr/bin/env bash
# Continue from the saved 100-window preflight; all GPU phases share one lock.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(realpath "${1:?Provide the experiment output root}")
start=${2:-preflight}
case "$start" in
    preflight|street|repeat) ;;
    *) printf 'Unknown starting phase: %s\n' "$start" >&2; exit 2 ;;
esac
cd "$repo"
status() { printf '%s\t%s\n' "$1" "$(date -Iseconds)" > "$out/pending.status"; }
trap 'status failed' ERR
status waiting_on_screen_100
while read -r state _ < "$out/series.status"; do
    case "$state" in
        screen_complete_rollout_not_scheduled|scheduled_manifests_complete) break ;;
        failed|pilot_timeout) status preflight_failed; exit 1 ;;
    esac
    sleep 60
done
python="$(dirname "$repo")/env/bin/python3.9"
if [[ "$start" == preflight ]]; then
    status screen_preflight_report
    "$python" methods/pritti/prepare_feedback_rounds.py screen "$out/screen-extended.json" "$out/screen-100.json" \
        "$out/screen" "$out/screen-followup.json"
    "$python" methods/pritti/feedback_evaluation.py screen "$out/screen" "$out/preflight-summary"

    status pilot_confirmation
    bash methods/pritti/run_feedback.sh "$out/pilot-confirmation" --manifest "$repo/methods/pritti/feedback_pilots.json"
else
    test -s "$out/screen-followup.json"
    test -s "$out/preflight-summary/summary.json"
    for sample in 2905 2964 11227; do
        test -s "$out/pilot-confirmation/$sample/report.json"
    done
fi

phases=(first additional repeat long)
if [[ "$start" == repeat ]]; then
    test -s "$out/rollouts/evaluation/summary.json"
    grep -q '^complete[[:space:]]' "$out/street/street.status"
    phases=(repeat long)
else
    status street
    source=outputs/pritti-homepage-runs/20261203/five-step
    if ! bash methods/pritti/run_feedback_street.sh "$out/street" "$source/layout_cache/layout_0.npy" \
        "$source/visualizations/seed_0/centerlines_0.npz"; then
        printf 'Street synthesis failed; see street/street.status and the run log.\n' >&2
    fi
fi

for phase in "${phases[@]}"; do
    status "rollout_$phase"
    target="$out/rollouts"
    [[ "$phase" != long ]] || target="$out/rollouts-long"
    bash methods/pritti/run_feedback.sh "$target" --manifest "$out/rollout-$phase.json"
    "$python" methods/pritti/feedback_evaluation.py rollouts "$target" "$target/evaluation"
    [[ "$phase" == long ]] || "$python" methods/pritti/feedback_reference.py score-batch \
        "$out/reference-cohort" "$target" "$target/evaluation/hidden-reference.json"
done

status screen_followup
PRITTI_CANDIDATE_SEEDS=3 bash methods/pritti/run_feedback.sh "$out/screen" --manifest "$out/screen-followup.json"
"$python" methods/pritti/feedback_evaluation.py screen "$out/screen" "$out/screen-summary"
"$python" methods/pritti/feedback_evaluation.py pool "$out/screen" "$out/fixed-pool"
status scheduled_runs_complete
