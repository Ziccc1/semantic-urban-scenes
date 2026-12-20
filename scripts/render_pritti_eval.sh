#!/bin/bash
set -eu
repo="$PWD"
out="$repo/outputs/benchmark/pritti-metrics"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti" KITTI360_DATASET="$(dirname "$repo")/dataset/dataset"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache" PRITTI_WORKSPACE="$repo" PRITTI_EXP_ROOT="$out"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT:$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
mkdir -p "$out"
exec 8>"$out/renderer.lock"
flock -n 8 || exit 3
exec ../env/bin/python3.9 -u scripts/render_pritti_eval.py >>"$out/render.log" 2>&1
