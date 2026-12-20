#!/usr/bin/env bash
# Run the cached first-step pilot in the same environment as PrITTI outpainting.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
out=$(realpath -m "${1:?Provide an output directory}")
if [[ "${2:-}" == "--manifest" ]]; then
    export PRITTI_FEEDBACK_MANIFEST="${3:?Provide a run manifest}"
fi
if [[ -n "${PRITTI_FEEDBACK_MANIFEST:-}" ]]; then
    export PRITTI_FEEDBACK_MANIFEST
    PRITTI_FEEDBACK_MANIFEST=$(realpath "$PRITTI_FEEDBACK_MANIFEST")
fi
sample="${2:-2013_05_28_drive_0006_sync/val/4136}"
first="${3:-$repo/outputs/pritti-road-repair/live-4136/visualizations/seed_0/scene_0_step_1/adopted_latent.pt}"
mkdir -p "$out"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo" PRITTI_EXP_ROOT="$out"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
export PRITTI_ROAD_REPAIR_WEIGHTS="$repo/outputs/pritti-road-repair/model/road_unet.pt"
export PRITTI_FEEDBACK_INPUT="$repo/outputs/pritti-outpaint/val-latents-fixed/latent_cache/$sample/lvae_latent.gz"
export PRITTI_FEEDBACK_FIRST="$first"
export PYTHONPATH="$repo/methods/pritti:$PRITTI_DEVKIT_ROOT:$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg EGL_PLATFORM=surfaceless PYTHONUNBUFFERED=1
if [[ -z "${PRITTI_FEEDBACK_MESH_PAIR:-}" ]]; then
    exec 9>"/tmp/pritti-feedback-$(id -u).lock"
    flock -x 9
    if [[ -n "${PRITTI_FEEDBACK_GPU_MARKER:-}" ]]; then
        touch "$PRITTI_FEEDBACK_GPU_MARKER"
    fi
fi
exec "$root/env/bin/python3.9" "$repo/methods/pritti/run_feedback.py" \
    py_func=iterative_outpainting seed=0 job_name=outpainting +diffusion=training_dit_model diffusion_model=dit_b_model \
    "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
    "autoencoder_checkpoint=\"$repo/weights/pritti/lvae.ckpt\"" \
    num_inference_timesteps=250 guidance_scale=4.0 outpainting.label=1 \
    "output_dir=\"$out\"" experiment_uid=2025.06.03.17.23.30
