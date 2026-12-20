#!/usr/bin/env bash
# WSL, local DiT-B checkpoint. Sampling only. Render and score separately.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$repo")
python="$root/env/bin/python3.9"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo"
export PRITTI_EXP_ROOT="$repo/outputs/benchmark/pritti-cfg1-$(date -u +%Y%m%dT%H%M%SZ)"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
p3d="$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT:$p3d${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$repo/outputs/benchmark"
mkdir "$PRITTI_EXP_ROOT"
echo "$PRITTI_EXP_ROOT"
log="$PRITTI_EXP_ROOT/run.log"
trap 'tail -c 2300 "$log" >&2' ERR
"$python" "$PRITTI_DEVKIT_ROOT/pritti/script/run_diffusion.py" \
  py_func=samples_caching seed=0 job_name=samples_caching \
  +diffusion=training_dit_model diffusion_model=dit_b_model \
  "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
  "cache.generated_samples_cache_path=\"$PRITTI_EXP_ROOT/samples_cache\"" \
  cache.generated_samples_cache_size=100 inference_batch_size=6 \
  num_inference_timesteps=250 guidance_scale=1.0 \
  "output_dir=\"$PRITTI_EXP_ROOT/run\"" experiment_uid=2025.06.03.17.23.30 >"$log" 2>&1
tail -c 650 "$log"
