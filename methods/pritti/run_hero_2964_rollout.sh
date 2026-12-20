#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
out=$(realpath -m "${1:?Provide output directory}")
steps="${2:-5}"
mkdir -p "$out"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo" PRITTI_EXP_ROOT="$out"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
export PRITTI_ROAD_REPAIR_WEIGHTS="$repo/outputs/pritti-road-repair/model/road_unet.pt"
export PRITTI_HERO_STEPS="$steps"
export PYTHONPATH="$repo/methods/pritti:$PRITTI_DEVKIT_ROOT:$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg EGL_PLATFORM=surfaceless PYTHONUNBUFFERED=1
exec "$root/env/bin/python3.9" "$repo/methods/pritti/run_hero_2964_rollout.py" \
  py_func=iterative_outpainting seed=0 job_name=outpainting +diffusion=training_dit_model diffusion_model=dit_b_model \
  "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
  "autoencoder_checkpoint=\"$repo/weights/pritti/lvae.ckpt\"" \
  num_inference_timesteps=250 guidance_scale=4.0 outpainting.label=1 \
  "output_dir=\"$out\"" experiment_uid=2025.06.03.17.23.30
