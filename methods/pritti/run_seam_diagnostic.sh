#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(dirname "$repo")
python="$root/env/bin/python3.9"
export PRITTI_DEVKIT_ROOT="$repo/third_party/pritti"
export KITTI360_DATASET="$root/dataset/dataset"
export PRITTI_WORKSPACE="$repo"
export PRITTI_EXP_ROOT="$repo/outputs/pritti-outpaint"
export PRITTI_CACHE_ROOT="$repo/outputs/pritti-3d/cache"
p3d="$repo/third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages"
export PYTHONPATH="$PRITTI_DEVKIT_ROOT:$p3d${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg

sample=2013_05_28_drive_0000_sync/val/11227
source="$PRITTI_EXP_ROOT/val-latents-fixed/latent_cache/$sample/lvae_latent.gz"
out="$PRITTI_EXP_ROOT/seam-11227"
cache="$out/input-latents"
test -s "$source"
mkdir -p "$cache/$sample"
cp -n "$source" "$cache/$sample/lvae_latent.gz"

"$python" "$PRITTI_DEVKIT_ROOT/pritti/script/run_diffusion.py" \
    py_func=iterative_outpainting seed=0 job_name=outpainting \
    +diffusion=training_dit_model diffusion_model=dit_b_model \
    "cache.latent_cache_path=\"$cache\"" \
    "diffusion_checkpoint=\"$repo/weights/pritti/ldm_b\"" \
    "autoencoder_checkpoint=\"$repo/weights/pritti/lvae.ckpt\"" \
    num_inference_timesteps=250 guidance_scale=4.0 \
    outpainting.label=1 outpainting.outpainting_examples=1 \
    outpainting.progressive.direction=up outpainting.progressive.target_blocks=1 \
    outpainting.progressive.save_layout=True "output_dir=\"$out\"" \
    experiment_uid=2025.06.03.17.23.30

ls -lh "$out/layout_cache/layout_0.npy" \
    "$out/visualizations/seed_0/initial_0.ply" \
    "$out/visualizations/seed_0/centerlines_0.npz"

"$python" - "$out" <<'PY'
from pathlib import Path
import sys

import numpy as np
import open3d as o3d

out = Path(sys.argv[1])
layout = np.load(out / "layout_cache/layout_0.npy", allow_pickle=True).item()
combined = o3d.geometry.TriangleMesh()
for obj in layout["objs"]:
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(obj["vertices"]),
        o3d.utility.Vector3iVector(obj["faces"]),
    )
    mesh.vertex_colors = o3d.utility.Vector3dVector(obj["vertex_colors"])
    mesh.transform(obj["transform"])
    combined += mesh
combined.compute_vertex_normals()
if not o3d.io.write_triangle_mesh(str(out / "expanded.ply"), combined):
    raise SystemExit("Expanded mesh export failed")

marker = o3d.geometry.LineSet(
    o3d.utility.Vector3dVector([[64, -32, 1], [64, 32, 1]]),
    o3d.utility.Vector2iVector([[0, 1]]),
)
marker.paint_uniform_color([1, 0, 0])
if not o3d.io.write_line_set(str(out / "seam.ply"), marker):
    raise SystemExit("Seam marker export failed")
print(out)
PY
