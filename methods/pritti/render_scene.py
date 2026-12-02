"""Export a locally generated normalized PrITTI layout as a colored 3D mesh."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("cache_root", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("mesh", type=Path)
    args = parser.parse_args()

    statistics = args.cache_root / "autoencoder_cache/min_max_values.json"
    if not statistics.is_file():
        parser.error(f"Run official dataset statistics first: {statistics}")
    os.environ["PRITTI_CACHE_ROOT"] = str(args.cache_root.resolve())
    os.environ["KITTI360_DATASET"] = str(args.dataset.resolve())

    import open3d as o3d
    import torch
    from pritti.autoencoder.modeling.models.lvae.lvae_config import LVAEConfig
    from pritti.diffusion.experiments.layouts_caching import make_3D_scene

    config = LVAEConfig()
    layout = torch.load(args.layout, map_location="cpu", weights_only=False)
    raster = layout["raster"].denormalize(denormalize_minmax=True)
    vector = layout["vector"].denormalize(config)
    meshes, _ = make_3D_scene(raster, vector, config)
    scene = o3d.geometry.TriangleMesh()
    for mesh in [meshes["ground_mesh"], *meshes["non_ground_meshes"]]:
        if not mesh.is_empty():
            scene += mesh
    if scene.is_empty():
        raise RuntimeError("PrITTI did not produce any scene geometry")
    scene.compute_vertex_normals()
    args.mesh.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.mesh), scene):
        raise RuntimeError(f"Could not write {args.mesh}")
    print(f"{args.mesh}: {len(scene.vertices)} vertices, {len(scene.triangles)} triangles")


if __name__ == "__main__":
    main()
