"""Run the upstream eight-neighbor sampler with serial inference and headless exports."""

import hashlib
import os
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from pritti.diffusion.experiments import outpainting
from pritti.diffusion.modeling.ldm_pipeline import LDMPipeline
from pritti.script.run_diffusion import main


def main_with_exports():
    original_inpaint = LDMPipeline.inpaint
    calls = 0
    checkpoint_dir = Path(os.environ["PRITTI_EIGHT_CHECKPOINT_DIR"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def serial_inpaint(self, *, gt_latents, gt_masks, gt_labels, **kwargs):
        nonlocal calls
        combined = ([], [], [])
        for latent, mask, class_label in zip(gt_latents, gt_masks, gt_labels):
            calls += 1
            fingerprint = hashlib.sha256(latent.detach().cpu().numpy().tobytes())
            fingerprint.update(mask.detach().cpu().numpy().tobytes())
            fingerprint.update(repr((class_label, kwargs)).encode())
            checkpoint = checkpoint_dir / f"block-{calls}-{fingerprint.hexdigest()[:16]}.pt"
            if checkpoint.is_file():
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                output = state["latent"].to(latent.device)
                raster, vector = self.decoder.decode(output[None])
                parts = ([output], raster.unpack(), vector.unpack())
                torch.set_rng_state(state["cpu_rng"])
                torch.cuda.set_rng_state(state["cuda_rng"], device=latent.device)
                print(f"Restored PrITTI expansion block {calls}/8", flush=True)
            else:
                print(f"PrITTI expansion block {calls}/8", flush=True)
                parts = original_inpaint(self, gt_latents=latent[None], gt_masks=mask[None],
                                         gt_labels=[class_label], **kwargs)
                pending = checkpoint.with_suffix(".tmp")
                torch.save({"latent": parts[0][0].detach().cpu(), "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(latent.device)}, pending)
                pending.replace(checkpoint)
                print(f"Saved PrITTI expansion block {calls}/8", flush=True)
            for target, source in zip(combined, parts):
                target.extend(source)
        return combined

    def save_scene(meshes, lookat_custom, eye_custom, save_file):
        merged = o3d.geometry.TriangleMesh()
        for mesh in meshes:
            if isinstance(mesh, o3d.geometry.TriangleMesh) and mesh.has_triangles():
                merged += mesh
        if merged.is_empty():
            raise ValueError(f"No scene geometry for {save_file}")
        merged.compute_vertex_normals()
        path = Path(save_file)
        if not o3d.io.write_triangle_mesh(str(path.with_suffix(".ply")), merged):
            raise IOError(f"Could not export {path.with_suffix('.ply')}")
        renderer = o3d.visualization.rendering.OffscreenRenderer(1500, 1120)
        renderer.scene.set_background([.94, .95, .96, 1.])
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        # The PLY stores the original semantic palette. Convert only the preview colors.
        colors = np.asarray(merged.vertex_colors)
        linear = np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055) ** 2.4)
        merged.vertex_colors = o3d.utility.Vector3dVector(linear)
        renderer.scene.add_geometry("layout", merged, material)
        target = np.array([32., 0., 0.])
        renderer.setup_camera(48., target, target + np.array([-70., -60., -200.]), [0., 0., -1.], .1, 500.)
        if not o3d.io.write_image(str(path), renderer.render_to_image()):
            raise IOError(f"Could not export {path}")

    LDMPipeline.inpaint = serial_inpaint
    outpainting.save_screenshot = save_scene
    main()


if __name__ == "__main__":
    main_with_exports()
