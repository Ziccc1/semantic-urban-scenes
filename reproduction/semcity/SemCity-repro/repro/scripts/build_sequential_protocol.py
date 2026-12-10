#!/usr/bin/env python3
"""Build the frozen 24-window SC-4 sequential-edit manifest from SC-2."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from local_editing import FORMAL_MASK_SHAPE, sha256, validate_bounds, write_json

SEED_PAIRS = ((0, 100), (1, 101), (2, 102))


def shifted(bounds: tuple[tuple[int, int], ...], mode: str) -> list[list[int]]:
    (x0, x1), (y0, y1), (z0, z1) = bounds
    shift = 16 if mode == "overlap" else 40
    if x1 + shift <= 248:
        x0, x1 = x0 + shift, x1 + shift
    elif x0 - shift >= 8:
        x0, x1 = x0 - shift, x1 - shift
    elif y1 + shift <= 248:
        y0, y1 = y0 + shift, y1 + shift
    elif y0 - shift >= 8:
        y0, y1 = y0 - shift, y1 - shift
    else:
        raise ValueError("cannot place sequential B mask")
    result = [[x0, x1], [y0, y1], [z0, z1]]
    validate_bounds(result, require_formal_shape=True)
    return result


def area(bounds: list[list[int]]) -> int:
    return (bounds[0][1] - bounds[0][0]) * (bounds[1][1] - bounds[1][0])


def intersection(a: list[list[int]], b: list[list[int]]) -> int:
    x = max(0, min(a[0][1], b[0][1]) - max(a[0][0], b[0][0]))
    y = max(0, min(a[1][1], b[1][1]) - max(a[1][0], b[1][0]))
    return x * y


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.formal_manifest.read_text(encoding="utf-8"))
    by_block = defaultdict(dict)
    for task in source["tasks"]:
        if task["mask_role"] == "boundary":
            by_block[task["spatial_block"]][task["sample_id"]] = task
    tasks = []
    blocks_by_type = defaultdict(list)
    for block, samples in by_block.items():
        scene_types = {sample["scene_type"] for sample in samples.values()}
        if len(scene_types) != 1:
            raise ValueError(f"{block}: mixed scene-type assignment")
        blocks_by_type[next(iter(scene_types))].append(block)
    selected_blocks = []
    for scene_type in ("road", "building", "mixed"):
        blocks = sorted(blocks_by_type[scene_type])[:4]
        if len(blocks) != 4:
            raise ValueError(f"{scene_type}: expected at least four formal blocks")
        selected_blocks.extend(blocks)
    for block in selected_blocks:
        samples = [by_block[block][key] for key in sorted(by_block[block])]
        if len(samples) != 4:
            raise ValueError(f"{block}: expected four formal windows")
        for mode, sample in zip(("disjoint", "overlap"), (samples[1], samples[2])):
            a_bounds = sample["mask_half_open_xyz"]
            b_bounds = shifted(validate_bounds(a_bounds, require_formal_shape=True), mode)
            overlap_area = intersection(a_bounds, b_bounds)
            expected = 0 if mode == "disjoint" else area(a_bounds) // 2
            if overlap_area != expected:
                raise RuntimeError(f"{sample['sample_id']}: {mode} overlap {overlap_area}, expected {expected}")
            tasks.append({key: sample[key] for key in
                          ("sample_id", "sequence", "frame_id", "condition", "invalid",
                           "spatial_block", "trajectory_distance_m", "scene_type")}
                         | {"edit_relation": mode, "mask_a_half_open_xyz": a_bounds,
                            "mask_b_half_open_xyz": b_bounds,
                            "overlap_area_xy_voxels": overlap_area,
                            "seed_pairs": [list(pair) for pair in SEED_PAIRS]})
    if len(tasks) != 24:
        raise RuntimeError(f"expected 24 sequential windows, got {len(tasks)}")
    payload = {"schema_version": "semcity-sequential-edit-v1",
               "source_formal_manifest": str(args.formal_manifest.resolve()),
               "source_formal_manifest_sha256": sha256(args.formal_manifest),
               "mask_shape_xyz": list(FORMAL_MASK_SHAPE),
               "task_count": len(tasks), "seed_pairs": [list(pair) for pair in SEED_PAIRS],
               "maximum_diffusion_calls": len(tasks) * len(SEED_PAIRS) * 3,
               "tasks": tasks}
    write_json(args.output, payload)
    print({"tasks": len(tasks), "calls": payload["maximum_diffusion_calls"],
           "sha256": sha256(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
