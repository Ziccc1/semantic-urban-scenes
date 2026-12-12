#!/usr/bin/env python3
"""Apply the frozen, mask-internal SemCity boundary anchoring ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

from inpaint_batch import expand_tasks
from local_editing import (BOUNDARY_BAND_XY, learning_lut, load_label, make_mask,
                           mask_rings, restore_protected, sha256, to_learning,
                           validate_bounds, write_json)

ROAD, BUILDING = 9, 13


def inverse_lut(yaml_path: Path) -> np.ndarray:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    mapping = {int(key): int(value) for key, value in config["learning_map_inv"].items()}
    lut = np.zeros(max(mapping) + 1, dtype=np.uint16)
    for learning_id, raw_id in mapping.items():
        lut[learning_id] = raw_id
    return lut


def correct(prediction: np.ndarray, condition: np.ndarray, mask: np.ndarray,
            scene_type: str, width: int = BOUNDARY_BAND_XY) -> tuple[np.ndarray, dict]:
    inside_ring, _ = mask_rings(mask, width)
    allowed_classes = {"road": (ROAD,), "building": (BUILDING,),
                       "mixed": (ROAD, BUILDING)}[scene_type]
    corrected = prediction.copy()
    by_class = {}
    for class_id in allowed_classes:
        changes = 0
        for z in range(prediction.shape[2]):
            protected_seed = (condition[:, :, z] == class_id) & ~mask[:, :, z]
            if not protected_seed.any():
                continue
            distance, nearest = distance_transform_edt(~protected_seed, return_indices=True)
            candidate = (inside_ring[:, :, z] & (corrected[:, :, z] == 0) &
                         (distance <= width))
            nearest_is_class = condition[nearest[0], nearest[1], z] == class_id
            candidate &= nearest_is_class
            changes += int(candidate.sum())
            corrected[:, :, z][candidate] = class_id
        by_class[str(class_id)] = changes
    changed = corrected != prediction
    if np.any(changed & ~inside_ring):
        raise RuntimeError("boundary correction escaped the allowed inner band")
    return corrected, {"changed_voxels": int(changed.sum()),
                       "changed_by_learning_class": by_class,
                       "inner_band_width_xy_voxels": width,
                       "policy": "fill empty prediction voxels only from nearest same-z protected road/building seed"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = expand_tasks(payload)
    forward, inverse = learning_lut(args.yaml), inverse_lut(args.yaml)
    records = []
    for index, task in enumerate(tasks, 1):
        folder = args.run_root / task["sample_id"] / task["mask_id"] / f"seed-{int(task['seed']):04d}"
        condition_raw = load_label(args.data_root / task["condition"])
        prediction_raw = load_label(folder / "prediction.label")
        condition = to_learning(condition_raw, forward)
        prediction = to_learning(prediction_raw, forward)
        bounds = validate_bounds(task["mask_half_open_xyz"], require_formal_shape=True)
        mask = make_mask(bounds)
        corrected, diagnostics = correct(prediction, condition, mask, task["scene_type"])
        corrected_raw = inverse[corrected]
        corrected_raw, pre_restore = restore_protected(corrected_raw, condition_raw, mask)
        corrected_raw.astype(np.uint16).tofile(folder / "prediction-corrected.label")
        corrected.astype(np.uint16).tofile(folder / "prediction-corrected.learning")
        record = {"sample_id": task["sample_id"], "mask_id": task["mask_id"],
                  "seed": int(task["seed"]), "scene_type": task["scene_type"],
                  "spatial_block": task["spatial_block"], **diagnostics,
                  "pre_restore_outside_raw_changes": pre_restore,
                  "outside_raw_changes": int(np.count_nonzero((corrected_raw != condition_raw) & ~mask)),
                  "outputs": {
                      "raw": {"path": str(folder / "prediction-corrected.label"),
                              "sha256": sha256(folder / "prediction-corrected.label")},
                      "learning": {"path": str(folder / "prediction-corrected.learning"),
                                   "sha256": sha256(folder / "prediction-corrected.learning")},
                  }}
        if record["outside_raw_changes"]:
            raise RuntimeError(f"{task['sample_id']}: corrected output changed protected raw labels")
        write_json(folder / "boundary-correction.json", record)
        records.append(record)
        if index % 25 == 0 or index == len(tasks):
            print(f"corrected {index}/{len(tasks)}", flush=True)
    write_json(args.run_root / "boundary-correction-index.json",
               {"schema_version": "semcity-boundary-correction-v1",
                "task_count": len(records),
                "triggered": sum(record["changed_voxels"] > 0 for record in records),
                "total_changed_voxels": sum(record["changed_voxels"] for record in records),
                "records": records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
