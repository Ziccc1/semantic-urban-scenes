#!/usr/bin/env python3
"""Append a derived added/removed/class-changed state to a SemCity web package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

SHAPE = (256, 256, 32)
COLORS = {
    1: ("added", "新增体素", "#17A673"),
    2: ("removed", "删除体素", "#D1495B"),
    3: ("class-change", "类别变化", "#F4B400"),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--semantic-kitti-yaml", type=Path, required=True)
    parser.add_argument("--bounds", type=int, nargs=6,
                        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
                        help="optional half-open xyz bounds restricting the displayed difference")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    states = {state["id"]: state for state in manifest["states"]}
    for state_id in (args.left, args.right):
        if state_id not in states:
            raise ValueError(f"missing state: {state_id}")
    config = yaml.safe_load(args.semantic_kitti_yaml.read_text(encoding="utf-8"))
    lut = np.zeros(max(config["learning_map"]) + 1, dtype=np.uint16)
    for raw, learning in config["learning_map"].items():
        lut[raw] = learning
    def load(state_id):
        raw = np.fromfile(args.manifest.parent / states[state_id]["native_path"], dtype=np.uint16)
        if raw.size != np.prod(SHAPE) or raw.max() >= len(lut):
            raise ValueError(f"invalid native state: {state_id}")
        return lut[raw].reshape(SHAPE)
    left, right = load(args.left), load(args.right)
    change = np.zeros(SHAPE, dtype=np.uint16)
    change[(left == 0) & (right != 0)] = 1
    change[(left != 0) & (right == 0)] = 2
    change[(left != 0) & (right != 0) & (left != right)] = 3
    if args.bounds:
        x0, x1, y0, y1, z0, z1 = args.bounds
        allowed = np.zeros(SHAPE, dtype=bool)
        allowed[x0:x1, y0:y1, z0:z1] = True
        change[~allowed] = 0
    xyz = np.argwhere(change != 0); codes = change[tuple(xyz.T)]
    centers = np.array([0.0, -25.6, -2.0]) + (xyz + .5) * .2
    native = Path("source") / f"{args.id}.label"
    display = Path("display") / f"{args.id}.json"
    (args.manifest.parent / native).parent.mkdir(exist_ok=True)
    (args.manifest.parent / display).parent.mkdir(exist_ok=True)
    change.tofile(args.manifest.parent / native)
    payload = {
        "voxel_size_xyz": [.2, .2, .2], "source_point_count": len(xyz),
        "exported_point_count": len(xyz), "display_downsampled": False,
        "points": [[round(float(x), 3), round(float(y), 3), round(float(z), 3), int(code)]
                   for (x, y, z), code in zip(centers, codes)],
    }
    (args.manifest.parent / display).write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    counts = {str(code): int(np.count_nonzero(change == code)) for code in COLORS}
    labels = [{"id": 0, "name": "unchanged", "color": "#FFFFFF", "role": "empty"}]
    labels += [{"id": code, "name": name, "label_zh": title, "color": color, "role": "semantic"}
               for code, (name, title, color) in COLORS.items()]
    result_state = {
        "id": args.id, "title": args.title, "role": "difference",
        "format": "voxel_points_json", "path": display.as_posix(),
        "native_path": native.as_posix(), "native_dtype": "uint16",
        "native_shape_xyz": list(SHAPE), "native_axis_order": ["x", "y", "z"],
        "native_sha256": digest(args.manifest.parent / native), "labels": labels,
        "difference": {"left_state": args.left, "right_state": args.right,
                       "counts": counts, "total": int(len(xyz))},
    }
    if args.id in states:
        manifest["states"][next(index for index, item in enumerate(manifest["states"])
                                if item["id"] == args.id)] = result_state
    else:
        manifest["states"].append(result_state)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"id": args.id, "counts": counts, "total": int(len(xyz))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
