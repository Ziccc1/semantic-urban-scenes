#!/usr/bin/env bash
# Produce three matched clips on the cached five-step road layout.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(realpath -m "${1:?Provide the street output root}")
layout=$(realpath "${2:?Provide the layout NPY}")
trajectory=$(realpath "${3:?Provide the centerline NPZ}")
weights="$repo/weights/pritti-street"
mkdir -p "$out"
status() { printf '%s\t%s\n' "$1" "$(date -Iseconds)" > "$out/street.status"; }
trap 'status failed' ERR
test -s "$layout"
test -s "$trajectory"
test -s "$weights/urban-architect-controlnet.pth"
test -s "$weights/stable-diffusion-2-1-base/download.json"
export PYTHONPATH="$weights/python${PYTHONPATH:+:$PYTHONPATH}"
export EGL_PLATFORM=surfaceless
status waiting_for_gpu
exec 9>"/tmp/pritti-feedback-$(id -u).lock"
flock -x 9
status running
for segment in '0 .34' '.33 .67' '.66 1'; do
    read -r lo hi <<< "$segment"
    clip="$out/clip-$lo"
    if [[ -s "$clip/metrics.json" && -s "$clip/street-baseline.webp" && -s "$clip/street-temporal.webp" ]]; then
        continue
    fi
    "$(dirname "$repo")/env/bin/python3.9" -u "$repo/methods/pritti/run_feedback_street.py" \
        --layout "$layout" --trajectory "$trajectory" --route-key sampled --route-fraction "$lo" "$hi" \
        --base "$weights/stable-diffusion-2-1-base" --controlnet "$weights/urban-architect-controlnet.pth" \
        --output "$clip" --frames 24
done
status complete
