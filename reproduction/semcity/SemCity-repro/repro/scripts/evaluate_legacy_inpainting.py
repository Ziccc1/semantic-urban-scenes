#!/usr/bin/env python3
"""SC-1 diagnostic for the original five-seed 00/001335 RePaint case."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate_local_editing import iou, semantic_scores
from local_editing import (learning_lut, load_label, make_mask, mask_rings,
                           to_learning, unpack_invalid, validate_bounds, write_json)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--invalid", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    condition_raw = load_label(Path(index["condition"]))
    lut = learning_lut(args.yaml); condition = to_learning(condition_raw, lut)
    valid = ~unpack_invalid(args.invalid)
    bounds = validate_bounds(index["mask_half_open_xyz"], require_even_xy=False,
                             require_formal_shape=False)
    mask = make_mask(bounds); inside_ring, _ = mask_rings(mask)
    records, predictions = [], []
    transfer = np.zeros((20, 20), dtype=np.int64)
    for sample in index["samples"]:
        output_raw = load_label(args.run_root / sample["path"])
        output = to_learning(output_raw, lut); predictions.append(output)
        region = mask & valid
        semantic_miou, per_class = semantic_scores(output, condition, region)
        ring_miou, _ = semantic_scores(output, condition, inside_ring & valid)
        np.add.at(transfer, (condition[region], output[region]), 1)
        records.append({"seed": int(sample["seed"]),
                        "raw_inside_changes": int(np.count_nonzero((output_raw != condition_raw) & mask)),
                        "raw_outside_changes": int(np.count_nonzero((output_raw != condition_raw) & ~mask)),
                        "pre_restore_outside_canonicalization_changes": sample.get("pre_restore_outside_canonicalization_changes"),
                        "learning_inside_changes": int(np.count_nonzero((output != condition) & mask)),
                        "learning_outside_changes": int(np.count_nonzero((output != condition) & ~mask)),
                        "occupancy_iou_inside": iou(output != 0, condition != 0, region),
                        "semantic_miou_inside": semantic_miou,
                        "semantic_miou_inner_ring": ring_miou,
                        "per_class_iou_inside": per_class})
    agreements = [float(np.mean(left[mask & valid] == right[mask & valid]))
                  for left, right in itertools.combinations(predictions, 2)]
    stack = np.stack([prediction[mask & valid] for prediction in predictions])
    entropies = []
    for column in stack.T:
        counts = np.bincount(column, minlength=20).astype(np.float64)
        probabilities = counts[counts > 0] / counts.sum()
        entropies.append(float(-(probabilities * np.log2(probabilities)).sum()))
    payload = {"schema_version": "semcity-sc1-diagnostic-v1",
               "condition": index["condition"], "mask_half_open_xyz": index["mask_half_open_xyz"],
               "seed_count": len(records), "records": records,
               "learning_transition_matrix_rows_gt_columns_prediction": transfer.tolist(),
               "mean_pairwise_learning_agreement": float(np.mean(agreements)),
               "mean_voxel_entropy_bits": float(np.mean(entropies))}
    write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
