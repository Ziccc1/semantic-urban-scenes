#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
python="$root/env/bin/python3.9"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo"
export PRITTI_EXP_ROOT="$repo/outputs/pritti-outpaint"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
p3d="$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT:$p3d${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg

export PYTHONPATH="$repo/methods/pritti:$PYTHONPATH"
base="$PRITTI_EXP_ROOT/abc"
latents="$PRITTI_EXP_ROOT/val-latents-fixed/latent_cache"
mode="${1:-screen}"

run() {
    PRITTI_ABC_STRATEGY="$1" "$python" "$PRITTI_DEVKIT_ROOT/pritti/script/run_diffusion.py" \
        py_func=iterative_outpainting seed=0 job_name=outpainting \
        +diffusion=training_dit_model diffusion_model=dit_b_model \
        "cache.latent_cache_path=\"$2\"" \
        "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
        "autoencoder_checkpoint=\"$repo/weights/pritti/lvae.ckpt\"" \
        num_inference_timesteps=250 guidance_scale=4.0 outpainting.label=1 \
        outpainting.progressive.direction=up \
        "outpainting.outpainting_examples=$3" "outpainting.progressive.target_blocks=$4" \
        outpainting.progressive.save_layout=True "output_dir=\"$5\"" \
        experiment_uid=2025.06.03.17.23.30
}

if [[ "$mode" == lightweight ]]; then
    sample="${2:?Provide sequence/val/frame}"
    export PRITTI_ROAD_REPAIR_WEIGHTS="${3:?Provide the road U-Net checkpoint}"
    case "$PRITTI_ROAD_REPAIR_WEIGHTS" in
        /*) ;;
        *) PRITTI_ROAD_REPAIR_WEIGHTS="$PWD/$PRITTI_ROAD_REPAIR_WEIGHTS" ;;
    esac
    test -f "$PRITTI_ROAD_REPAIR_WEIGHTS"
    input="$PRITTI_EXP_ROOT/lightweight-inputs/${sample//\//_}"
    test -f "$latents/$sample/lvae_latent.gz"
    mkdir -p "$input/$sample"
    cp -n "$latents/$sample/lvae_latent.gz" "$input/$sample/lvae_latent.gz"
    output="${4:?Provide output path}"
    case "$output" in
        /*) ;;
        *) output="$PWD/$output" ;;
    esac
    run F "$input" 1 1 "$output"
elif [[ "$mode" == batch-item ]]; then
    strategy="${2:?Provide A or E}"
    [[ "$strategy" == A || "$strategy" == E ]]
    run "$strategy" "${3:?Provide input cache}" "${6:-1}" "${4:?Provide step count}" "${5:?Provide output path}"
elif [[ "$mode" == screen ]]; then
    screen="$base/screen"
    if [[ "${3:-}" == next ]]; then
        export PRITTI_ABC_PREVIOUS_SCREEN="$screen/visualizations/seed_0/target_paths_subset.csv"
        test -s "$PRITTI_ABC_PREVIOUS_SCREEN"
        screen="$base/screen-next"
    fi
    if [[ "${3:-}" == third ]]; then
        first="$base/screen/visualizations/seed_0/target_paths_subset.csv"
        second="$base/screen-next/visualizations/seed_0/target_paths_subset.csv"
        test -s "$first" && test -s "$second" || exit 1
        export PRITTI_ABC_PREVIOUS_SCREEN="$first:$second"
        screen="$base/screen-third"
    fi
    if [[ "${3:-}" == holdout ]]; then
        first="$base/screen/visualizations/seed_0/target_paths_subset.csv"
        second="$base/screen-next/visualizations/seed_0/target_paths_subset.csv"
        third="$base/screen-third/visualizations/seed_0/target_paths_subset.csv"
        test -s "$first" && test -s "$second" && test -s "$third" || exit 1
        export PRITTI_ABC_PREVIOUS_SCREEN="$first:$second:$third"
        screen="$base/screen-holdout"
    fi
    run A "$latents" "${2:-5}" 1 "$screen"
    "$python" - "$screen" "$latents" <<'PY'
import json, sys
from pathlib import Path
root, latents = map(Path, sys.argv[1:])
rows = [json.loads(p.read_text()) for p in sorted(root.glob("visualizations/seed_0/scene_*_step_1/record.json"))]
eligible = []
for row in rows:
    sample = Path(row["sample"]).relative_to(latents)
    gap = row["first"]["longest_missing_run_m"]
    print(f"{sample}: longest missing run {gap:.2f} m")
    if gap >= 1:
        eligible.append((gap, str(sample)))
if eligible:
    print("Candidate to inspect:", max(eligible)[1])
else:
    print("No eligible row in this screen; increase the candidate count.")
PY
elif [[ "$mode" == compare ]]; then
    sample="${2:?Provide sequence/val/frame from the screen output}"
    input="$base/inputs/${sample//\//_}"
    test -f "$latents/$sample/lvae_latent.gz"
    mkdir -p "$input/$sample"
    cp -n "$latents/$sample/lvae_latent.gz" "$input/$sample/lvae_latent.gz"
    result="$base/comparison/${sample//\//_}"
    for strategy in A B C; do
        run "$strategy" "$input" 1 2 "$result/$strategy"
    done
    "$python" - "$result" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/visualizations/seed_0/scene_*_step_*/record.json"))]
assert {(r["strategy"], r["step"]) for r in rows} == {(s, i) for s in "ABC" for i in (1, 2)}
(root / "summary.json").write_text(json.dumps(rows, indent=2))
print(root / "summary.json")
PY
elif [[ "$mode" == full ]]; then
    sample="${2:?Provide sequence/val/frame}"
    export PRITTI_CANDIDATE_SEEDS="${3:-3}"
    [[ "$PRITTI_CANDIDATE_SEEDS" =~ ^[1-9][0-9]*$ ]]
    input="$base/inputs/${sample//\//_}"
    test -s "$latents/$sample/lvae_latent.gz"
    mkdir -p "$input/$sample"
    cp -n "$latents/$sample/lvae_latent.gz" "$input/$sample/lvae_latent.gz"
    result="$base/full/${sample//\//_}/seeds-$PRITTI_CANDIDATE_SEEDS"
    for strategy in D E; do
        done_path="$result/$strategy/visualizations/seed_0/scene_0_step_2/record.json"
        layout_path="$result/$strategy/layout_cache/layout_0.npy"
        if [[ ! -s "$done_path" || ! -s "$layout_path" ]]; then
            run "$strategy" "$input" 1 2 "$result/$strategy"
        fi
    done
    "$python" "$repo/methods/pritti/render_candidate_report.py" "$result"
else
    echo "Usage: $0 screen [COUNT] | compare SEQUENCE/val/FRAME | full SEQUENCE/val/FRAME [SEEDS_PER_MASK] | lightweight SEQUENCE/val/FRAME CHECKPOINT OUTPUT" >&2
    exit 2
fi
