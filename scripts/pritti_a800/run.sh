#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
export MODE="${1:-bench}" RATE="${RATE:-8}" BATCH="${2:-0}"
export PRITTI_WORKSPACE="$root" PRITTI_DEVKIT_ROOT="$root/upstream"
export PRITTI_CACHE_ROOT="$root/cache" PRITTI_EXP_ROOT="$root/results"
export KITTI360_DATASET="${KITTI360_DATASET:-$root/templates}"
export PYTHONPATH="$root/upstream:$root/vendor" MPLBACKEND=Agg EGL_PLATFORM=surfaceless
export HYDRA_FULL_ERROR=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
out="$PRITTI_EXP_ROOT"
py="${PRITTI_PYTHON:-$root/env/bin/python}"
src="$root/upstream/pritti/script"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "Another command is using this output directory"; exit 2; }
common=(seed=0 +diffusion=training_dit_model diffusion_model=dit_b_model experiment_uid=2025.06.03.17.23.30)
case "$MODE" in
check)
    "$py" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Select one CUDA GPU"
from pritti.script import run_diffusion, run_metrics, run_preprocessing
from pritti.diffusion.experiments import samples_caching
import pytorch3d
print(torch.cuda.get_device_name(),torch.__version__,samples_caching.MAP_ID_TO_RANGE_STR)
PY
    ;;
bench|full)
    if [[ "$MODE" == full ]]; then
        [[ "$BATCH" =~ ^(6|12|24|48|96)$ ]] || { echo "Usage: bash run.sh full BATCH"; exit 2; }
        "$py" - <<'PY'
import json,os,shutil
from pathlib import Path
if not Path("results/full/protocol.json").exists():
    a=json.load(open("results/benchmark.json"))
    assert int(os.environ["BATCH"]) in [x["batch"] for x in a["runs"]], "Benchmark this batch first"
    assert shutil.disk_usage(".").free>25*10**9, "Keep 25 GB free for raw cache and export"
PY
    fi
    sha256sum --quiet --check SHA256SUMS
    "$py" generate.py py_func=samples_caching job_name=samples_caching "${common[@]}" \
       "diffusion_checkpoint=$root/model" "cache.generated_samples_cache_path=$out/$MODE/samples_cache" \
       cache.generated_samples_cache_size=50000 num_inference_timesteps=250 guidance_scale=1.0 \
       "output_dir=$out/logs/$MODE-$(date +%Y%m%d-%H%M%S)" 2>&1 | tee -a "$out/$MODE.log"
    ;;
verify) "$py" generate.py ;;
render)
    MODE=verify "$py" generate.py
    "$py" "$src/run_diffusion.py" py_func=semantic_maps_rendering job_name=semantic_maps_rendering \
        "${common[@]}" "cache.generated_samples_cache_path=$out/full/samples_cache" \
        cache.generated_samples_cache_size=50000 "output_dir=$out/render" worker.threads_per_node=16
    ;;
reference)
    test -s "$KITTI360_DATASET/data_poses/poses_5_15_5.txt" && test -d "$KITTI360_DATASET/data_3d_bboxes" || { echo 'Set KITTI360_DATASET to the authorized KITTI-360 root'; exit 2; }
    PATH="$(dirname "$py"):$PATH"
    bash upstream/scripts/preprocessing/semantic_maps_rendering.sh
    bash upstream/scripts/preprocessing/reference_sampling_fps.sh
    ;;
pair)
    test -f "$root/cache/semantic_cache/reference_batch_fps_1000.txt"
    "$py" "$src/run_metrics.py" py_func=generation_fps seed=0 job_name=generation_metrics \
        "cache.semantic_cache_path=$root/cache/semantic_cache" \
        "cache.generated_samples_cache_path=$out/render/semantic_cache" \
        cache.generated_samples_cache_size=50000 cache.num_samples=1000 \
        "output_dir=$out/eval" experiment_uid=2025.06.03.17.23.30
    ;;
score)
    unset PYTHONPATH
    "$root/metrics-env/bin/python" "$root/upstream/pritti/metrics/generation/evaluator.py" \
        "$out/eval/ref_batch_fps_1000.npz" "$out/eval/samples_batch_fps_1000.npz" --mode fps 2>&1 | tee "$out/scores.txt"
    ;;
*) echo "Usage: bash run.sh check|bench|full BATCH|verify|render|reference|pair|score"; exit 2 ;;
esac
