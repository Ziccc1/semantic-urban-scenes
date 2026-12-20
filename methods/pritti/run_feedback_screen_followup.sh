#!/usr/bin/env bash
# Resume a bounded screen manifest and aggregate the saved paired results.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(realpath "${1:?Provide the experiment output root}")
manifest=$(realpath "${2:?Provide the bounded screen manifest}")
cd "$repo"
status() { printf '%s\t%s\n' "$1" "$(date -Iseconds)" > "$out/screen-followup-five.status"; }
trap 'status failed' ERR
status running
PRITTI_CANDIDATE_SEEDS=3 bash methods/pritti/run_feedback.sh "$out/screen" --manifest "$manifest"
python="$(dirname "$repo")/env/bin/python3.9"
"$python" methods/pritti/feedback_evaluation.py screen "$out/screen" "$out/screen-summary"
"$python" methods/pritti/feedback_evaluation.py pool "$out/screen" "$out/fixed-pool"
status complete
