"""Compare independent street frames with visibility-aware temporal reprojection."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from run_street_view_pilot import generate_frame, load_pipeline, prepare


PROMPT = ("A realistic dashboard-camera photograph of a quiet German residential street, "
          "bright overcast daylight, soft diffuse light, natural colors, balanced exposure")


def reproject(current, previous, image):
    depth, rgb, current_camera = current
    old_depth, old_rgb, old_camera = previous
    iy, ix = np.indices(depth.shape, dtype=np.float32)
    focal, px, py = (current_camera["intrinsic"][0][0], current_camera["intrinsic"][0][2],
                     current_camera["intrinsic"][1][2])
    world = (np.array(current_camera["eye_m"]) + depth[..., None] * (
        np.array(current_camera["forward"])
        + ((ix + .5 - px) / focal)[..., None] * current_camera["right"]
        + ((iy + .5 - py) / focal)[..., None] * current_camera["down"]))
    relative = world - old_camera["eye_m"]
    z = relative @ np.asarray(old_camera["forward"])
    safe_z = np.where(z > 0, z, 1.)
    old = old_camera["intrinsic"]
    x = np.floor(old[0][2] + old[0][0] * (relative @ old_camera["right"]) / safe_z).astype(int)
    y = np.floor(old[1][2] + old[1][1] * (relative @ old_camera["down"]) / safe_z).astype(int)
    valid = (depth > 0) & (z > 0) & (x >= 0) & (y >= 0) & (x < old_depth.shape[1]) & (y < old_depth.shape[0])
    y = y.clip(0, old_depth.shape[0] - 1)
    x = x.clip(0, old_depth.shape[1] - 1)
    measured = old_depth[y, x]
    valid &= (measured > 0) & (np.abs(measured - z) <= np.maximum(.25, .02 * z))
    valid &= (rgb == old_rgb[y, x]).all(axis=-1)
    return image[y, x], valid


def frame_record(folder):
    with np.load(folder / "street-condition.npz") as data:
        return data["depth_m"], data["semantic_rgb"], json.loads((folder / "street-camera.json").read_text())


def animation(path, frames):
    frames[0].save(path, format="WEBP", save_all=True, append_images=frames[1:], duration=110, loop=0)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.trajectory) as data:
        route = data[args.route_key].astype(float)
    if len(route) < args.frames:
        raise ValueError("Trajectory needs at least one distinct route point per frame")
    if args.route_key == "route":
        route[:, 2] -= .5  # Same half-meter offset as PrITTI's sampled centerlines.
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    lo, hi = args.route_fraction
    start, end = distances[-1] * lo + 1, distances[-1] * hi - 1
    if end - start < 5:
        raise ValueError("Trajectory covers less than 5 meters")
    indices = np.searchsorted(distances, np.linspace(start, end, args.frames))
    if len(set(indices)) != args.frames:
        raise ValueError("Trajectory sampling produced duplicate camera locations")
    centerline = args.output / "cameras.npz"
    np.savez(centerline, sampled=route)
    pipeline = None
    baseline, temporal, metrics = [], [], []
    last = last_output = last_raw = None
    for i, index in enumerate(indices):
        folder = args.output / f"{i:03d}"
        if not (folder / "street-condition.npz").exists():
            prepare(SimpleNamespace(layout=args.layout, centerline=centerline, output=folder, camera_index=int(index)))
        if args.prepare_only:
            continue
        frame = folder / "baseline.png"
        if not frame.exists():
            if pipeline is None:
                pipeline = load_pipeline(args.base, args.controlnet)
            generate_frame(pipeline, folder / "street-condition.npz", frame, PROMPT, args.seed + i, 1.0)
        current = frame_record(folder)
        raw = np.array(Image.open(frame).convert("RGB"))
        corrected = raw.copy()
        if i:
            warped, visible = reproject(current, last, last_output)
            corrected[visible] = np.rint(.55 * raw[visible] + .45 * warped[visible]).astype(np.uint8)
            independent, _ = reproject(current, last, last_raw)
            error = lambda a, b: float(np.abs(a[visible].astype(float) - b[visible]).mean()) if visible.any() else None
            metrics.append({"frame": i, "common_pixels": int(visible.sum()),
                            "raw_reprojection_mae": error(raw, independent),
                            "temporal_reprojection_mae": error(corrected, warped)})
        picture = Image.fromarray(corrected)
        picture.save(folder / "temporal.png")
        baseline.append(Image.fromarray(raw))
        temporal.append(picture)
        last, last_output, last_raw = current, corrected, raw
    if args.prepare_only:
        return
    animation(args.output / "street-baseline.webp", baseline)
    animation(args.output / "street-temporal.webp", temporal)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--route-key", default="route", choices=("route", "sampled"))
    parser.add_argument("--route-fraction", type=float, nargs=2, default=(0., 1.))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--controlnet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.route_fraction[0] < args.route_fraction[1] <= 1 or args.frames < 2:
        parser.error("Route fractions must increase within [0, 1] and at least two frames are required")
    run(args)


if __name__ == "__main__":
    main()
