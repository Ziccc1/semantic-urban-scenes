"""Project a PrITTI layout and synthesize one controlled street-view frame."""

import argparse
import json
import pickle
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image


# Urban Architect's KITTI-360 semantic conditioning palette.
PALETTE = {
    "vehicle_small": (0, 0, 255),
    "vehicle_big": (0, 0, 255),
    "vehicle_large": (0, 0, 255),
    "human": (255, 0, 0),
    "two_wheeler": (0, 0, 110),
    "pole": (153, 153, 153),
    "traffic_control": (153, 153, 153),
    "object": (255, 255, 255),
    "ground": (128, 64, 128),
    "road": (128, 64, 128),
    "sidewalk": (244, 35, 232),
    "parking": (250, 170, 160),
    "construction_small": (70, 70, 70),
    "construction_big": (70, 70, 70),
    "vegetation_ellipsoid": (107, 142, 35),
    "vegetation_cuboid": (107, 142, 35),
    "terrain": (152, 251, 152),
}
SIZE = 512
FOCAL = 552.554261
PRINCIPAL = (234.049453, 306.769549)


def prepare(args):
    import open3d as o3d

    layout = np.load(args.layout, allow_pickle=True).item()
    with np.load(args.centerline) as centerline:
        points = centerline["sampled"]
    index = getattr(args, "camera_index", None)
    if index is None:
        index = int(np.argmin(np.abs(points[:, 0] - args.camera_x)))
    eye = points[index].copy()
    # The PrITTI centerline is already half a meter above the road.
    eye[2] -= 1.0
    forward = points[min(index + 12, len(points) - 1)] - points[max(index - 12, 0)]
    forward[2] = 0.0
    forward /= np.linalg.norm(forward)
    down = np.array([0.0, 0.0, 1.0])
    right = np.cross(down, forward)

    vertices, triangles, colors = [], [], []
    num_vertices = 0
    for obj in layout["objs"]:
        faces = np.asarray(obj["faces"], dtype=np.int64)
        if not len(faces):
            continue
        xyz = np.asarray(obj["vertices"])
        # PrITTI already exports vertices in world coordinates.
        vertices.append(xyz)
        triangles.append(faces + num_vertices)
        num_vertices += len(xyz)
        colors.extend([PALETTE.get(obj["name"], (255, 255, 255))] * len(faces))

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.concatenate(vertices).astype(np.float32)),
                        o3d.core.Tensor(np.concatenate(triangles).astype(np.uint32)))
    pixels = np.arange(SIZE, dtype=np.float32) + 0.5
    horizontal, vertical = np.meshgrid((pixels - PRINCIPAL[0]) / FOCAL,
                                       (pixels - PRINCIPAL[1]) / FOCAL)
    directions = forward + horizontal[..., None] * right + vertical[..., None] * down
    rays = np.concatenate((np.broadcast_to(eye, directions.shape), directions), axis=-1)
    hits = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    depth = hits["t_hit"].numpy()
    valid = np.isfinite(depth)
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[valid] = np.asarray(colors, dtype=np.uint8)[hits["primitive_ids"].numpy()[valid]]
    depth[~valid] = 0
    road = np.all(rgb == PALETTE["road"], axis=-1)
    if not (0.05 < valid.mean() and 0.01 < road.mean()):
        raise RuntimeError(f"Street camera misses geometry or road: {valid.mean():.1%} hit, {road.mean():.1%} road")

    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.output / "street-semantic.png")
    depth_preview = np.where(valid, 255 * (1 - np.clip(depth / 65, 0, 1)), 0)
    Image.fromarray(depth_preview.astype(np.uint8)).save(args.output / "street-depth.png")
    semantic = rgb.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
    condition = np.concatenate((semantic, depth[None] / 200), axis=0)[None]
    np.savez_compressed(args.output / "street-condition.npz", condition=condition, depth_m=depth,
                        semantic_rgb=rgb)
    metadata = {"layout": str(args.layout), "centerline": str(args.centerline), "eye_m": eye.tolist(),
                "forward": forward.tolist(), "right": right.tolist(), "down": down.tolist(),
                "height_above_road_m": 1.5, "shape": list(condition.shape),
                "hit_fraction": float(valid.mean()), "road_or_ground_fraction": float(road.mean()),
                "intrinsic": [[FOCAL, 0, PRINCIPAL[0]], [0, FOCAL, PRINCIPAL[1]], [0, 0, 1]]}
    (args.output / "street-camera.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def load_controlnet_state(path):
    import torch

    # The upstream training checkpoint stores its CLI configuration alongside the weights.
    class ControlNetUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in {("argparse", "Namespace"), ("collections", "OrderedDict"),
                                  ("torch._utils", "_rebuild_tensor_v2")}:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Unsupported ControlNet checkpoint field: {module}.{name}")

    restricted_pickle = ModuleType("controlnet_pickle")
    restricted_pickle.Unpickler = ControlNetUnpickler
    return torch.load(path, map_location="cpu", pickle_module=restricted_pickle,
                      weights_only=False, mmap=True)["state_dict"]


def load_pipeline(base_path, controlnet_path):
    import torch
    from diffusers import (ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionPipeline,
                           UniPCMultistepScheduler)

    variant = json.loads((base_path / "download.json").read_text(encoding="utf-8"))["variant"]
    base = StableDiffusionPipeline.from_pretrained(base_path, local_files_only=True, variant=variant,
                                                  torch_dtype=torch.float16, use_safetensors=True)
    controlnet = ControlNetModel.from_unet(base.unet, conditioning_channels=4, load_weights_from_unet=False)
    controlnet.load_state_dict(load_controlnet_state(controlnet_path), strict=True)
    pipe = StableDiffusionControlNetPipeline(
        vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer, unet=base.unet,
        controlnet=controlnet.to(dtype=torch.float16), scheduler=UniPCMultistepScheduler.from_config(base.scheduler.config),
        safety_checker=base.safety_checker, feature_extractor=base.feature_extractor,
        requires_safety_checker=base.config.requires_safety_checker,
    )
    pipe.enable_model_cpu_offload()
    return pipe


def generate_frame(pipe, condition_path, output, prompt, seed, strength):
    import torch

    with np.load(condition_path) as data:
        condition = torch.from_numpy(data["condition"])
    print(f"Generating {output}, seed {seed}, ControlNet strength {strength}", flush=True)
    result = pipe(prompt, image=condition, height=SIZE, width=SIZE, num_inference_steps=20,
                  generator=torch.Generator(device="cuda").manual_seed(seed),
                  controlnet_conditioning_scale=strength)
    if result.nsfw_content_detected and result.nsfw_content_detected[0]:
        raise RuntimeError("The street-view sample did not pass the diffusion pipeline safety checker")
    result.images[0].save(output)


def generate(args):
    pipe = load_pipeline(args.base, args.controlnet)
    generate_frame(pipe, args.output / "street-condition.npz", args.output / "street-photo.png",
                   args.prompt, args.seed, args.control_strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    projection = commands.add_parser("prepare")
    projection.add_argument("--layout", type=Path, required=True)
    projection.add_argument("--centerline", type=Path, required=True)
    projection.add_argument("--output", type=Path, required=True)
    projection.add_argument("--camera-x", type=float, default=44.0)
    projection.set_defaults(run=prepare)
    synthesis = commands.add_parser("generate")
    synthesis.add_argument("--base", type=Path, required=True)
    synthesis.add_argument("--controlnet", type=Path, required=True)
    synthesis.add_argument("--output", type=Path, required=True)
    synthesis.add_argument("--seed", type=int, default=0)
    synthesis.add_argument("--prompt", default="A realistic photograph of an urban street, viewed from a car")
    synthesis.add_argument("--control-strength", type=float, default=1.0)
    synthesis.set_defaults(run=generate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
