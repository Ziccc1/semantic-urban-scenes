#!/bin/bash
set -eu
cd outputs/benchmark/pritti-metrics
exec 9>score.lock
flock -n 9 || exit 3
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=2
test -s verified.json
test -s classify_image_graph_def.pb
# NumPy 1.24 removed np.bool, the upstream evaluator's alias for bool.
/tmp/pritti-score-$(id -u)/bin/python -u -c 'import numpy as np,runpy,sys; np.bool=bool; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' ../../../third_party/pritti/pritti/metrics/generation/evaluator.py verified_ref_fps_1000.npz verified_gen_fps_1000.npz --mode fps --nhood_size 3 >scores.log 2>&1
tail -6 scores.log
