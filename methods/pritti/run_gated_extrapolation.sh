#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
python="$root/env/bin/python3.9"
prefix=$(realpath "${1:?Specify the saved five-step run}")
out=$(realpath -m "${2:?Specify an output directory}")
mkdir -p "$out"

export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo" PRITTI_EXP_ROOT="$out"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT:$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg EGL_PLATFORM=surfaceless PYTHONUNBUFFERED=1
export PRITTI_GATED_PREFIX="$prefix/visualizations/seed_0"

printf 'started\t%s\n' "$(date -Iseconds)" > "$out/status"
if test -s "$out/summary.json" || "$python" "$repo/methods/pritti/run_gated_extrapolation.py" \
    py_func=iterative_outpainting seed=0 job_name=outpainting +diffusion=training_dit_model diffusion_model=dit_b_model \
    "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
    "autoencoder_checkpoint=\"$repo/weights/pritti/lvae.ckpt\"" \
    num_inference_timesteps=250 guidance_scale=4.0 outpainting.label=1 outpainting.progressive.target_blocks=5 \
    "output_dir=\"$out\"" experiment_uid=2025.06.03.17.23.30; then
    if test -f "$out/layout_cache/layout_0.npy"; then
        reference=()
        if test -s "$prefix/full-extrapolation.ply"; then
            reference=(--reference-mesh "$prefix/full-extrapolation.ply")
        fi
        if ! "$python" "$repo/methods/pritti/render_homepage_extrapolation.py" "$out" --shaded "${reference[@]}"; then
            printf 'render-failed\t%s\n' "$(date -Iseconds)" > "$out/status"
            exit 1
        fi
    fi
    printf 'complete\t%s\n' "$(date -Iseconds)" > "$out/status"
else
    code=$?
    printf 'failed:%s\t%s\n' "$code" "$(date -Iseconds)" > "$out/status"
    exit "$code"
fi
