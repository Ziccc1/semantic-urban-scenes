#!/usr/bin/env python3
"""Deterministically select sequence-08 spatial blocks, frames and paired masks."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from local_editing import (FORMAL_MASK_SHAPE, FORMAL_SEEDS, learning_lut,
                           load_label, mask_rings, sha256, to_learning,
                           unpack_invalid, write_json)

ROAD = 9
BUILDING = 13
MASK_X, MASK_Y, _ = FORMAL_MASK_SHAPE


def rectangle_sum(integral: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> int:
    return int(integral[x1, y1] - integral[x0, y1] - integral[x1, y0] + integral[x0, y0])


def integral(values: np.ndarray) -> np.ndarray:
    result = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.int64)
    result[1:, 1:] = values.astype(np.int64).cumsum(0).cumsum(1)
    return result


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1]) and max(a[2], b[2]) < min(a[3], b[3])


def side_hits(target: np.ndarray, rect: tuple[int, int, int, int], width: int = 2) -> list[int]:
    x0, x1, y0, y1 = rect
    return [int(target[x0:min(x0 + width, x1), y0:y1].sum()),
            int(target[max(x1 - width, x0):x1, y0:y1].sum()),
            int(target[x0:x1, y0:min(y0 + width, y1)].sum()),
            int(target[x0:x1, max(y1 - width, y0):y1].sum())]


def expanded_ring_sum(target_i: np.ndarray, rect: tuple[int, int, int, int], width: int = 2) -> int:
    x0, x1, y0, y1 = rect
    ex0, ex1 = max(0, x0 - width), min(256, x1 + width)
    ey0, ey1 = max(0, y0 - width), min(256, y1 + width)
    return rectangle_sum(target_i, ex0, ex1, ey0, ey1) - rectangle_sum(target_i, x0, x1, y0, y1)


def choose_masks(learning: np.ndarray, invalid: np.ndarray, scene_type: str) -> dict | None:
    valid_counts = (~invalid).sum(axis=2)
    occupied = np.any((learning != 0) & ~invalid, axis=2)
    road = np.any((learning == ROAD) & ~invalid, axis=2)
    building = np.any((learning == BUILDING) & ~invalid, axis=2)
    targets = {"road": road, "building": building,
               "mixed": road | building}
    target = targets[scene_type]
    target_i, road_i, building_i = integral(target), integral(road), integral(building)
    valid_i, occupied_i = integral(valid_counts), integral(occupied)
    candidates = []
    for x0 in range(8, 256 - MASK_X - 7, 4):
        x1 = x0 + MASK_X
        for y0 in range(8, 256 - MASK_Y - 7, 4):
            y1 = y0 + MASK_Y
            rect = (x0, x1, y0, y1)
            inside = rectangle_sum(target_i, x0, x1, y0, y1)
            outer = expanded_ring_sum(target_i, rect)
            sides = side_hits(target, rect)
            touched = sum(value > 0 for value in sides)
            road_inside = rectangle_sum(road_i, x0, x1, y0, y1)
            building_inside = rectangle_sum(building_i, x0, x1, y0, y1)
            mixed_ok = scene_type != "mixed" or (road_inside >= 8 and building_inside >= 8)
            required_sides = 2 if scene_type == "road" else 1
            if inside >= 12 and outer >= 2 and touched >= required_sides and mixed_ok:
                valid = rectangle_sum(valid_i, x0, x1, y0, y1)
                score = touched * 100000 + min(inside, 500) * 100 + min(outer, 100) * 10 + valid / 1000
                candidates.append((score, rect, valid, inside, outer, touched,
                                   road_inside, building_inside))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]))
    boundary = candidates[0]
    brect, bvalid = boundary[1], boundary[2]

    controls = []
    for x0 in range(8, 256 - MASK_X - 7, 4):
        x1 = x0 + MASK_X
        for y0 in range(8, 256 - MASK_Y - 7, 4):
            y1 = y0 + MASK_Y
            rect = (x0, x1, y0, y1)
            if overlap(rect, brect):
                continue
            valid = rectangle_sum(valid_i, x0, x1, y0, y1)
            if bvalid and abs(valid - bvalid) / bvalid > 0.10:
                continue
            target_inside = rectangle_sum(target_i, x0, x1, y0, y1)
            outer = expanded_ring_sum(target_i, rect)
            occupied_inside = rectangle_sum(occupied_i, x0, x1, y0, y1)
            touched = sum(value > 0 for value in side_hits(target, rect))
            if occupied_inside < 8 or (target_inside >= 12 and outer >= 2 and touched >= 1):
                continue
            score = abs(valid - bvalid) * 100 + outer * 10 + touched
            controls.append((score, rect, valid, occupied_inside, target_inside, outer))
    if not controls:
        return None
    controls.sort(key=lambda item: (item[0], item[1]))
    control = controls[0]

    def bounds(rect):
        x0, x1, y0, y1 = rect
        return [[x0, x1], [y0, y1], [0, 32]]

    return {
        "boundary": {"mask_half_open_xyz": bounds(brect), "valid_voxels": int(bvalid),
                     "target_inside_bev": int(boundary[3]), "target_outer_bev": int(boundary[4]),
                     "touched_sides": int(boundary[5]), "road_inside_bev": int(boundary[6]),
                     "building_inside_bev": int(boundary[7])},
        "control": {"mask_half_open_xyz": bounds(control[1]), "valid_voxels": int(control[2]),
                    "occupied_inside_bev": int(control[3]), "target_inside_bev": int(control[4]),
                    "target_outer_bev": int(control[5])},
    }


def cumulative_distance(poses_path: Path) -> np.ndarray:
    poses = np.loadtxt(poses_path, dtype=np.float64).reshape(-1, 3, 4)
    xy = poses[:, :2, 3]
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def spaced(items: list[dict], count: int, min_span_m: float = 0.0,
           min_gap_m: float = 10.0) -> list[dict] | None:
    """Select frames by travelled distance, rejecting stationary/repeated windows."""
    ordered = sorted(items, key=lambda item: (item["trajectory_distance_m"], item["frame_id"]))
    if len(ordered) < count:
        return None
    distances = np.asarray([item["trajectory_distance_m"] for item in ordered], dtype=np.float64)
    if distances[-1] - distances[0] < min_span_m:
        return None
    eligible = [ordered[0]]
    for item in ordered[1:]:
        if item["trajectory_distance_m"] - eligible[-1]["trajectory_distance_m"] >= min_gap_m:
            eligible.append(item)
    if len(eligible) < count:
        return None
    indexes = np.linspace(0, len(eligible) - 1, count).round().astype(int)
    selected = [eligible[index] for index in indexes]
    selected_distances = [item["trajectory_distance_m"] for item in selected]
    if any(right - left < min_gap_m for left, right in zip(selected_distances, selected_distances[1:])):
        return None
    return selected


def choose_blocks(by_type: dict[str, dict[int, list[dict]]]) -> tuple[dict, dict]:
    development_used = set()
    development, formal = {}, {}
    for scene_type in ("road", "building", "mixed"):
        dev_candidates = [(block, spaced(items, 3)) for block, items in by_type[scene_type].items()]
        dev_candidates = [(block, samples) for block, samples in dev_candidates if samples is not None]
        dev_candidates.sort(key=lambda item: (item[0]))
        selected_dev = next(((block, samples) for block, samples in dev_candidates
                             if block not in development_used), None)
        dev = selected_dev[0] if selected_dev else None
        if dev is None:
            raise RuntimeError(f"no isolated development block for {scene_type}")
        development_used.add(dev)
        development[scene_type] = (dev, selected_dev[1])

    formal_used = set()
    for scene_type in ("road", "building", "mixed"):
        available = []
        for block, items in by_type[scene_type].items():
            if block in development_used:
                continue
            max_count = min(4, len(items))
            samples = None
            while max_count > 0 and samples is None:
                samples = spaced(items, max_count)
                max_count -= 1
            if samples:
                available.append((block, samples))
        available.sort(key=lambda item: (item[0] in formal_used, -len(item[1]), item[0]))
        groups, remaining = [], 20
        for block, samples in available:
            if remaining <= 0:
                break
            take = min(remaining, len(samples))
            groups.append((block, samples[:take])); formal_used.add(block); remaining -= take
        if remaining:
            raise RuntimeError(f"{scene_type}: missing {remaining} distance-separated formal windows")
        if len(groups) < 4:
            raise RuntimeError(f"{scene_type}: formal windows cover only {len(groups)} spatial blocks")
        formal[scene_type] = groups
    if len(formal_used) < 12:
        raise RuntimeError(f"formal selection covers only {len(formal_used)} unique spatial blocks")
    return development, formal


def task(sample: dict, scene_type: str, block: int, mask_id: str,
         mask: dict, split: str) -> dict:
    return {
        "sample_id": f"08-{sample['frame_id']:06d}", "sequence": "08",
        "frame_id": sample["frame_id"], "condition": sample["condition"],
        "invalid": sample["invalid"], "spatial_block": f"seq08-{block:03d}",
        "trajectory_distance_m": sample["trajectory_distance_m"],
        "scene_type": scene_type, "split": split,
        "mask_id": mask_id, "mask_role": mask_id,
        "mask_half_open_xyz": mask["mask_half_open_xyz"],
        "mask_diagnostics": {key: value for key, value in mask.items()
                             if key != "mask_half_open_xyz"},
        "seeds": list(FORMAL_SEEDS), "formal": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sequence = args.data_root / "08"
    distances = cumulative_distance(sequence / "poses.txt")
    lut = learning_lut(args.yaml)
    by_type = {name: defaultdict(list) for name in ("road", "building", "mixed")}
    inventory = []
    labels = sorted((sequence / "voxels").glob("*.label"))
    labels = [path for path in labels if int(path.stem) % 5 == 0]
    for index, label_path in enumerate(labels, 1):
        frame = int(label_path.stem)
        invalid_path = label_path.with_suffix(".invalid")
        learning = to_learning(load_label(label_path), lut)
        invalid = unpack_invalid(invalid_path)
        block = int(math.floor(float(distances[frame]) / 100.0))
        record = {"frame_id": frame,
                  "condition": str(label_path.relative_to(args.data_root)),
                  "invalid": str(invalid_path.relative_to(args.data_root)),
                  "trajectory_distance_m": round(float(distances[frame]), 3),
                  "spatial_block_index": block, "masks": {}}
        for scene_type in ("road", "building", "mixed"):
            masks = choose_masks(learning, invalid, scene_type)
            if masks is not None:
                record["masks"][scene_type] = masks
                by_type[scene_type][block].append({**record, "selected_masks": masks})
        inventory.append(record)
        if index % 50 == 0 or index == len(labels):
            print(f"scanned {index}/{len(labels)}", flush=True)

    development, formal = choose_blocks(by_type)
    formal_block_count = len({block for groups in formal.values() for block, _ in groups})
    dev_tasks, formal_tasks = [], []
    selected_summary = {"development": {}, "formal": {}}
    for scene_type, (block, samples) in development.items():
        selected_summary["development"][scene_type] = {"block": block,
                                                       "frames": [s["frame_id"] for s in samples]}
        for sample in samples:
            for mask_id in ("boundary", "control"):
                dev_tasks.append(task(sample, scene_type, block, mask_id,
                                      sample["selected_masks"][mask_id], "development"))
    for scene_type, groups in formal.items():
        selected_summary["formal"][scene_type] = []
        for block, samples in groups:
            selected_summary["formal"][scene_type].append({"block": block,
                                                            "frames": [s["frame_id"] for s in samples]})
            for sample in samples:
                for mask_id in ("boundary", "control"):
                    formal_tasks.append(task(sample, scene_type, block, mask_id,
                                             sample["selected_masks"][mask_id], "formal"))

    args.output.mkdir(parents=True, exist_ok=True)
    common = {"schema_version": "semcity-local-edit-v1", "sequence": "08",
              "selection": {"spatial_block_length_m": 100, "development_blocks": 3,
                            "formal_blocks_minimum": 12, "formal_windows": 60,
                            "formal_blocks_actual": formal_block_count,
                            "formal_windows_per_scene_type": 20,
                            "maximum_windows_per_block_and_scene_type": 4,
                            "minimum_within_block_distance_m": 10,
                            "mask_shape_xyz": list(FORMAL_MASK_SHAPE),
                            "mask_start_stride_xy": 4, "boundary_band_xy_voxels": 5,
                            "seeds": list(FORMAL_SEEDS)}}
    write_json(args.output / "candidate-inventory.json", {**common, "frames": inventory})
    write_json(args.output / "development-manifest.json", {**common, "tasks": dev_tasks})
    write_json(args.output / "formal-manifest.json", {**common, "tasks": formal_tasks})
    write_json(args.output / "selection-summary.json", {**common, **selected_summary})
    summary = {"development_task_specs": len(dev_tasks),
               "development_outputs": len(dev_tasks) * len(FORMAL_SEEDS),
               "formal_task_specs": len(formal_tasks),
               "formal_outputs": len(formal_tasks) * len(FORMAL_SEEDS),
               "formal_manifest_sha256": sha256(args.output / "formal-manifest.json")}
    write_json(args.output / "protocol-summary.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
