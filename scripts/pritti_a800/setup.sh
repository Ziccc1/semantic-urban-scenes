#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
[[ $(uname -m) == x86_64 ]] || { echo "Linux x86_64 required"; exit 1; }
command -v conda >/dev/null || { echo "Use a Linux image with Miniconda"; exit 1; }
case "${1:-main}" in
main)
    sha256sum --check --quiet SHA256SUMS
    nvidia-smi --query-gpu=name,memory.total --format=csv
    p="$root/env"
    [[ -x "$p/bin/python" ]] || conda create -y -p "$p" python=3.9 pip=23.3.1
    "$p/bin/python" -m pip install 'pip==23.3.1' 'setuptools==80.9.0' wheel
    "$p/bin/python" -m pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
    "$p/bin/python" -m pip install -r requirements.txt
    bash run.sh check
    ;;
metrics)
    p="$root/metrics-env"
    [[ -x "$p/bin/python" ]] || conda create -y -p "$p" python=3.9 pip
    "$p/bin/python" -m pip install 'tensorflow[and-cuda]==2.17.1' 'numpy==1.26.4' scipy tqdm requests
    ;;
*) echo 'Usage: bash setup.sh [main|metrics]'; exit 2;;
esac
