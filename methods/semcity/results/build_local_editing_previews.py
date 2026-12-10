#!/usr/bin/env python3
"""Render deterministic top views for the formal local-editing web case and report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

SHAPE = (256, 256, 32)


def palette(config):
    max_raw = max(config["learning_map"])
    lut = np.zeros(max_raw + 1, dtype=np.uint16)
    for raw, learning in config["learning_map"].items():
        lut[raw] = learning
    colors = np.full((20, 3), 245, dtype=np.uint8)
    for learning in range(1, 20):
        raw = config["learning_map_inv"][learning]
        b, g, r = config["color_map"][raw]
        colors[learning] = [r, g, b]
    return lut, colors


def topview(path: Path, lut: np.ndarray, colors: np.ndarray, bounds=None, size=768,
            direct_labels=False):
    raw = np.fromfile(path, dtype=np.uint16).reshape(SHAPE)
    learning = raw if direct_labels else lut[raw]
    occupied = learning > 0
    z = np.where(occupied, np.arange(SHAPE[2]), -1).argmax(axis=2)
    top = np.take_along_axis(learning, z[..., None], axis=2)[..., 0]
    image = Image.fromarray(colors[top].transpose(1, 0, 2)).resize((size, size), Image.Resampling.NEAREST)
    if bounds:
        (x0, x1), (y0, y1), _ = bounds
        draw = ImageDraw.Draw(image)
        draw.rectangle((x0 / 256 * size, y0 / 256 * size, x1 / 256 * size, y1 / 256 * size),
                       outline="#e63946", width=max(3, size // 160))
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--sequential-example", type=Path)
    parser.add_argument("--semantic-kitti-yaml", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--control-output", type=Path, required=True)
    args = parser.parse_args(); args.assets.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.semantic_kitti_yaml.read_text(encoding="utf-8"))
    lut, colors = palette(config)
    manifest = json.loads((args.example / "manifest.json").read_text(encoding="utf-8"))
    bounds = manifest["regions"][0]["native_bounds_half_open_xyz"]
    def export_package(root, payload, prefix, default_bounds):
        result = {}
        for item in payload["states"]:
            item_colors = colors
            direct = bool(item.get("labels"))
            if direct:
                item_colors = np.full((256, 3), 245, dtype=np.uint8)
                for label in item["labels"]:
                    item_colors[label["id"]] = tuple(bytes.fromhex(label["color"][1:]))
            image = topview(root / item["native_path"], lut, item_colors, default_bounds,
                            direct_labels=direct)
            target = args.assets / f"method-semcity-{prefix}-{item['id']}.webp"
            image.save(target, quality=91); result[item["id"]] = image
        return result
    previews = export_package(args.example, manifest, "formal", bounds)
    if args.sequential_example:
        sequential_manifest = json.loads((args.sequential_example / "manifest.json").read_text(encoding="utf-8"))
        sequential_bounds = sequential_manifest["regions"][1]["native_bounds_half_open_xyz"]
        export_package(args.sequential_example, sequential_manifest, "sequential", sequential_bounds)
    control_bounds = [[216, 248], [28, 48], [0, 32]]
    control = topview(args.control_output, lut, colors, control_bounds)
    panels = [
        (previews["condition"], "Condition"),
        (previews["original-seed-0002"], "Boundary success: seed 2, mIoU 0.917"),
        (control, "Control failure: seed 0, mIoU 0.000"),
        (previews["corrected-seed-0002"], "Boundary correction (ablation)"),
    ]
    width, panel_size, header = 1600, 800, 76
    canvas = Image.new("RGB", (width, 2 * (panel_size + header)), "white")
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default(size=24)
    for index, (image, title) in enumerate(panels):
        col, row = index % 2, index // 2
        resized = image.resize((panel_size, panel_size), Image.Resampling.NEAREST)
        canvas.paste(resized, (col * panel_size, row * (panel_size + header) + header))
        draw.text((col * panel_size + 18, row * (panel_size + header) + 22), title, fill="#17222b", font=font)
    canvas.save(args.report_output, quality=95)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
