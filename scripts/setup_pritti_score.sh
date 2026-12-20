#!/bin/bash
set -eu
out=outputs/benchmark/pritti-metrics
mkdir -p "$out"
cd "$out"
envdir=/tmp/pritti-score-$(id -u)
[[ -x "$envdir/bin/python" ]] || ../../../../env/bin/python3.9 -m venv "$envdir"
"$envdir/bin/python" -m pip install --retries 2 --timeout 35 -i https://pypi.tuna.tsinghua.edu.cn/simple tensorflow-cpu==2.17.1 numpy==1.26.4 scipy==1.13.1 requests tqdm >install.log 2>&1 || "$envdir/bin/python" -m pip install --retries 2 --timeout 35 -i https://pypi.org/simple tensorflow-cpu==2.17.1 numpy==1.26.4 scipy==1.13.1 requests tqdm >>install.log 2>&1
"$envdir/bin/python" -c 'import tensorflow as tf;print(tf.__version__)'
