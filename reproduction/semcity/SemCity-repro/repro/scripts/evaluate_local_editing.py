#!/usr/bin/env python3
"""Evaluate SemCity local editing by region, structure, seed and spatial block."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label

from inpaint_batch import expand_tasks
from local_editing import (learning_lut, load_label, make_mask, mask_rings,
                           to_learning, unpack_invalid, validate_bounds, write_json)

ROAD, BUILDING = 9, 13
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator else None


def iou(prediction: np.ndarray, target: np.ndarray, region: np.ndarray) -> float | None:
    intersection = int(np.count_nonzero(prediction & target & region))
    union = int(np.count_nonzero((prediction | target) & region))
    return safe_ratio(intersection, union)


def semantic_scores(prediction: np.ndarray, target: np.ndarray,
                    region: np.ndarray) -> tuple[float | None, dict[str, float | None]]:
    per_class = {}
    values = []
    for class_id in range(1, 20):
        score = iou(prediction == class_id, target == class_id, region)
        per_class[str(class_id)] = score
        if score is not None:
            values.append(score)
    return (float(np.mean(values)) if values else None), per_class


def boundary(binary: np.ndarray) -> np.ndarray:
    result = np.zeros_like(binary)
    result[:-1] |= binary[:-1] != binary[1:]
    result[1:] |= binary[:-1] != binary[1:]
    result[:, :-1] |= binary[:, :-1] != binary[:, 1:]
    result[:, 1:] |= binary[:, :-1] != binary[:, 1:]
    return result & binary


def edge_f1(prediction: np.ndarray, target: np.ndarray, region: np.ndarray) -> float | None:
    pred_edge, target_edge = boundary(prediction) & region, boundary(target) & region
    if not pred_edge.any() and not target_edge.any():
        return None
    pred_match = pred_edge & binary_dilation(target_edge, structure=FOUR)
    target_match = target_edge & binary_dilation(pred_edge, structure=FOUR)
    precision = safe_ratio(int(pred_match.sum()), int(pred_edge.sum()))
    recall = safe_ratio(int(target_match.sum()), int(target_edge.sum()))
    if precision is None or recall is None or precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def side_anchors(road: np.ndarray, bounds: tuple[tuple[int, int], ...], width: int = 2) -> list[np.ndarray]:
    (x0, x1), (y0, y1), _ = bounds
    sides = []
    side = np.zeros_like(road); side[max(0, x0-width):x0, y0:y1] = road[max(0, x0-width):x0, y0:y1]; sides.append(side)
    side = np.zeros_like(road); side[x1:min(256, x1+width), y0:y1] = road[x1:min(256, x1+width), y0:y1]; sides.append(side)
    side = np.zeros_like(road); side[x0:x1, max(0, y0-width):y0] = road[x0:x1, max(0, y0-width):y0]; sides.append(side)
    side = np.zeros_like(road); side[x0:x1, y1:min(256, y1+width)] = road[x0:x1, y1:min(256, y1+width)]; sides.append(side)
    return sides


def connectivity(prediction: np.ndarray, target: np.ndarray,
                 bounds: tuple[tuple[int, int], ...]) -> dict:
    target_components, _ = label(target, structure=FOUR)
    pred_components, _ = label(prediction, structure=FOUR)
    anchors = side_anchors(target, bounds)
    should_connect = connected = should_separate = false_connected = 0
    for left, right in itertools.combinations(range(4), 2):
        a, b = anchors[left], anchors[right]
        if not a.any() or not b.any():
            continue
        target_a = set(np.unique(target_components[a])) - {0}
        target_b = set(np.unique(target_components[b])) - {0}
        pred_a = set(np.unique(pred_components[a])) - {0}
        pred_b = set(np.unique(pred_components[b])) - {0}
        if target_a & target_b:
            should_connect += 1
            connected += int(bool(pred_a & pred_b))
        else:
            should_separate += 1
            false_connected += int(bool(pred_a & pred_b))
    return {"road_pairs_should_connect": should_connect,
            "road_pairs_connected": connected,
            "road_pairs_should_separate": should_separate,
            "road_pairs_false_connected": false_connected,
            "road_connection_rate": safe_ratio(connected, should_connect),
            "road_false_connection_rate": safe_ratio(false_connected, should_separate)}


def evaluate_one(task: dict, data_root: Path, run_root: Path,
                 lut: np.ndarray, prediction_file: str = "prediction.label") -> tuple[dict, np.ndarray, np.ndarray]:
    seed = int(task["seed"])
    folder = run_root / task["sample_id"] / task["mask_id"] / f"seed-{seed:04d}"
    condition_path = data_root / task["condition"]
    invalid_path = data_root / task["invalid"]
    condition_raw = load_label(condition_path)
    target = to_learning(condition_raw, lut)
    invalid = unpack_invalid(invalid_path)
    valid = ~invalid
    prediction_raw = load_label(folder / prediction_file)
    before_raw = load_label(folder / "prediction-before-raw-restore.label")
    prediction = to_learning(prediction_raw, lut)
    bounds = validate_bounds(task["mask_half_open_xyz"], require_formal_shape=True)
    mask = make_mask(bounds)
    inside_ring, outside_ring = mask_rings(mask)
    inside_valid, ring_valid = mask & valid, inside_ring & valid

    occupancy_iou = iou(prediction != 0, target != 0, inside_valid)
    ring_occupancy_iou = iou(prediction != 0, target != 0, ring_valid)
    semantic_miou, per_class = semantic_scores(prediction, target, inside_valid)
    ring_miou, _ = semantic_scores(prediction, target, ring_valid)
    road_target = np.any((target == ROAD) & valid, axis=2)
    road_prediction = np.any((prediction == ROAD) & valid, axis=2)
    building_target = np.any((target == BUILDING) & valid, axis=2)
    building_prediction = np.any((prediction == BUILDING) & valid, axis=2)
    ring_bev = inside_ring.any(axis=2)
    record = {
        "sample_id": task["sample_id"], "mask_id": task["mask_id"], "seed": seed,
        "spatial_block": task["spatial_block"], "scene_type": task["scene_type"],
        "mask_role": task["mask_role"], "prediction_file": prediction_file,
        "valid_inside_voxels": int(inside_valid.sum()),
        "raw_inside_changes": int(np.count_nonzero((prediction_raw != condition_raw) & mask)),
        "raw_outside_changes": int(np.count_nonzero((prediction_raw != condition_raw) & ~mask)),
        "raw_outside_changes_before_restore": int(np.count_nonzero((before_raw != condition_raw) & ~mask)),
        "learning_inside_changes": int(np.count_nonzero((prediction != target) & mask)),
        "learning_outside_changes": int(np.count_nonzero((prediction != target) & ~mask)),
        "occupancy_iou_inside": occupancy_iou, "semantic_miou_inside": semantic_miou,
        "occupancy_iou_inner_ring": ring_occupancy_iou,
        "semantic_miou_inner_ring": ring_miou,
        "road_iou_inside": iou(prediction == ROAD, target == ROAD, inside_valid),
        "building_iou_inside": iou(prediction == BUILDING, target == BUILDING, inside_valid),
        "building_edge_f1_inner_ring": edge_f1(building_prediction, building_target, ring_bev),
        "per_class_iou_inside": per_class,
    }
    record.update(connectivity(road_prediction, road_target, bounds))
    return record, prediction, inside_valid


def seed_stability(groups: dict[tuple[str, str], list[tuple[dict, np.ndarray, np.ndarray]]]) -> list[dict]:
    results = []
    for (sample_id, mask_id), items in sorted(groups.items()):
        predictions = [item[1] for item in items]
        region = items[0][2]
        agreements = []
        for left, right in itertools.combinations(predictions, 2):
            agreements.append(float(np.mean(left[region] == right[region])))
        stack = np.stack([prediction[region] for prediction in predictions])
        entropy = []
        for column in stack.T:
            counts = np.bincount(column, minlength=20).astype(np.float64)
            probabilities = counts[counts > 0] / counts.sum()
            entropy.append(float(-(probabilities * np.log2(probabilities)).sum()))
        first = items[0][0]
        results.append({"sample_id": sample_id, "mask_id": mask_id,
                        "spatial_block": first["spatial_block"],
                        "scene_type": first["scene_type"], "mask_role": first["mask_role"],
                        "seed_count": len(items),
                        "mean_pairwise_learning_agreement": float(np.mean(agreements)) if agreements else None,
                        "mean_voxel_entropy_bits": float(np.mean(entropy)) if entropy else None})
    return results


def aggregate(records: list[dict], bootstrap_samples: int = 10000) -> dict:
    metrics = ["occupancy_iou_inside", "semantic_miou_inside", "occupancy_iou_inner_ring",
               "semantic_miou_inner_ring", "road_connection_rate",
               "road_false_connection_rate", "building_edge_f1_inner_ring"]
    rng = np.random.default_rng(2024)
    output = {}
    for scene_type in ("road", "building", "mixed"):
        for role in ("boundary", "control"):
            subset = [record for record in records
                      if record["scene_type"] == scene_type and record["mask_role"] == role]
            blocks = sorted({record["spatial_block"] for record in subset})
            key = f"{scene_type}/{role}"
            output[key] = {"output_count": len(subset), "block_count": len(blocks), "metrics": {}}
            for metric in metrics:
                block_values = []
                for block in blocks:
                    values = [record[metric] for record in subset
                              if record["spatial_block"] == block and record[metric] is not None]
                    if values:
                        block_values.append(float(np.mean(values)))
                if not block_values:
                    output[key]["metrics"][metric] = None
                    continue
                values = np.asarray(block_values)
                boot = np.asarray([rng.choice(values, size=len(values), replace=True).mean()
                                   for _ in range(bootstrap_samples)])
                output[key]["metrics"][metric] = {
                    "mean": float(values.mean()), "block_values": block_values,
                    "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                }
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--prediction-file", default="prediction.label")
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0,num-shards)")
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = [task for index, task in enumerate(expand_tasks(payload))
             if index % args.num_shards == args.shard_index]
    lut = learning_lut(args.yaml)
    records, groups = [], defaultdict(list)
    for index, task in enumerate(tasks, 1):
        record, prediction, region = evaluate_one(task, args.data_root, args.run_root, lut,
                                                  args.prediction_file)
        records.append(record)
        groups[(record["sample_id"], record["mask_id"])].append((record, prediction, region))
        if index % 25 == 0 or index == len(tasks):
            print(f"evaluated {index}/{len(tasks)}", flush=True)
    stability = seed_stability(groups)
    summary = aggregate(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "per-output.json", records)
    write_json(args.output / "seed-stability.json", stability)
    write_json(args.output / "block-bootstrap-summary.json", summary)
    flat = [{key: value for key, value in record.items() if key != "per_class_iou_inside"}
            for record in records]
    if flat:
        with (args.output / "per-output.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader(); writer.writerows(flat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
