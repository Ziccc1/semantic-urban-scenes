#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 PYTHON DATASET NORMALIZED_LAYOUT OUTPUT_DIR" >&2
    exit 2
fi

python=$(realpath "$1")
export KITTI360_DATASET=$(realpath "$2")
layout=$(realpath "$3")
mkdir -p "$4"
output=$(realpath "$4")
methods_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PRITTI_DEVKIT_ROOT=$(realpath "$methods_dir/../../third_party/pritti")
export PRITTI_WORKSPACE="$output"
export PRITTI_EXP_ROOT="$output"
export PRITTI_CACHE_ROOT="$output/cache"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1
export MPLBACKEND=Agg

entry="$PRITTI_DEVKIT_ROOT/pritti/script/run_preprocessing.py"
cache="$PRITTI_CACHE_ROOT/autoencoder_cache"
if [[ ! -s "$cache/min_max_values.json" ]]; then
    "$python" "$entry" py_func=preprocessing seed=0 job_name=preprocessing \
        "cache.autoencoder_cache_path=\"$cache\"" "output_dir=\"$output/preprocessing\"" \
        worker.threads_per_node=4
    "$python" "$entry" py_func=dataset_statistics seed=0 job_name=dataset_statistics \
        "cache.autoencoder_cache_path=\"$cache\"" "output_dir=\"$output/statistics\""
fi

"$python" "$methods_dir/render_scene.py" "$layout" "$PRITTI_CACHE_ROOT" \
    "$KITTI360_DATASET" "$output/scene.ply"
