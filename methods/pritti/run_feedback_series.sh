#!/usr/bin/env bash
# Keep new GPU work behind the two-step pilot. Each phase can be resumed independently.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
out=$(realpath -m "${1:?Provide the experiment output root}")
pilot=$(realpath -m "${2:?Provide the two-step pilot directory}")
mkdir -p "$out"
cd "$repo"
status="$out/series.status"
trap 'printf "failed\t%s\n" "$(date -Iseconds)" > "$status"' ERR
echo "$$" > "$out/series.pid"

for ((poll=0; poll<90; poll++)); do
    state=$(/usr/bin/python3 - "$pilot/report.json" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
print(json.loads(p.read_text())["status"] if p.exists() else "pending")
PY
)
    case "$state" in
        complete|feedback_rejected|repair_not_adopted) break ;;
    esac
    printf 'waiting_on_4136\t%s\n' "$(date -Iseconds)" > "$status"
    sleep 30
done
case "$state" in
    complete|feedback_rejected|repair_not_adopted) ;;
    *) printf 'pilot_timeout\t%s\n' "$(date -Iseconds)" > "$status"; exit 1 ;;
esac

if [[ "$state" == complete && -f "$out/rollout-reviewed.json" ]]; then
    printf 'formal_rollout\t%s\n' "$(date -Iseconds)" > "$status"
    bash methods/pritti/run_feedback.sh "$out/rollouts" --manifest "$out/rollout-reviewed.json"
fi

printf 'screen_100\t%s\n' "$(date -Iseconds)" > "$status"
bash methods/pritti/run_feedback.sh "$out/screen" --manifest "$out/screen-100.json"

if [[ -f "$out/screen-followup.json" ]]; then
    printf 'screen_followup\t%s\n' "$(date -Iseconds)" > "$status"
    bash methods/pritti/run_feedback.sh "$out/screen" --manifest "$out/screen-followup.json"
fi

if [[ "$state" == complete && -f "$out/rollout-reviewed.json" ]]; then
    printf 'scheduled_manifests_complete\t%s\n' "$(date -Iseconds)" > "$status"
else
    printf 'screen_complete_rollout_not_scheduled\t%s\n' "$(date -Iseconds)" > "$status"
fi
