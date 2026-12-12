#!/usr/bin/env python3
"""Evaluate SC-4 direct-B versus A-then-B and AE round-trip controls."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_local_editing import iou, semantic_scores
from local_editing import (learning_lut, load_label, make_mask, mask_rings,
                           to_learning, unpack_invalid, validate_bounds, write_json)


def ratio_changed(left: np.ndarray, right: np.ndarray, region: np.ndarray) -> float | None:
    count = int(region.sum())
    return float(np.count_nonzero((left != right) & region) / count) if count else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    lut = learning_lut(args.yaml)
    records = []
    for task_index, task in enumerate(manifest["tasks"], 1):
        condition_raw = load_label(args.data_root / task["condition"])
        target = to_learning(condition_raw, lut)
        valid = ~unpack_invalid(args.data_root / task["invalid"])
        mask_a = make_mask(validate_bounds(task["mask_a_half_open_xyz"], require_formal_shape=True))
        mask_b = make_mask(validate_bounds(task["mask_b_half_open_xyz"], require_formal_shape=True))
        union, overlap = mask_a | mask_b, mask_a & mask_b
        a_minus_b = mask_a & ~mask_b
        b_ring, _ = mask_rings(mask_b)
        task_root = args.run_root / task["sample_id"] / task["edit_relation"]
        original_roundtrip = to_learning(load_label(task_root / "original-ae-roundtrip.label"), lut)
        for pair_index, (seed_a, seed_b) in enumerate(task["seed_pairs"]):
            folder = task_root / f"pair-{pair_index}"
            direct_raw = load_label(folder / "direct-b.label")
            a_raw = load_label(folder / "edit-a.label")
            sequential_raw = load_label(folder / "a-then-b.label")
            direct, a_result, sequential = (to_learning(value, lut)
                                             for value in (direct_raw, a_raw, sequential_raw))
            a_roundtrip = to_learning(load_label(folder / "edit-a-ae-roundtrip.label"), lut)
            b_valid, ring_valid = mask_b & valid, b_ring & valid
            direct_miou, _ = semantic_scores(direct, target, b_valid)
            sequential_miou, _ = semantic_scores(sequential, target, b_valid)
            record = {
                "sample_id": task["sample_id"], "spatial_block": task["spatial_block"],
                "scene_type": task["scene_type"], "edit_relation": task["edit_relation"],
                "pair_index": pair_index, "seed_a": int(seed_a), "seed_b": int(seed_b),
                "union_outside_raw_changes": int(np.count_nonzero((sequential_raw != condition_raw) & ~union)),
                "a_minus_b_raw_changes_after_second": int(np.count_nonzero((sequential_raw != a_raw) & a_minus_b)),
                "overlap_first_edit_overwrite_rate": ratio_changed(a_result, sequential, overlap & valid),
                "a_minus_b_learning_change_rate": ratio_changed(a_result, sequential, a_minus_b & valid),
                "direct_vs_sequential_change_rate_in_b": ratio_changed(direct, sequential, b_valid),
                "direct_occupancy_iou_in_b": iou(direct != 0, target != 0, b_valid),
                "sequential_occupancy_iou_in_b": iou(sequential != 0, target != 0, b_valid),
                "direct_semantic_miou_in_b": direct_miou,
                "sequential_semantic_miou_in_b": sequential_miou,
                "occupancy_iou_delta_sequential_minus_direct": (
                    iou(sequential != 0, target != 0, b_valid)
                    - iou(direct != 0, target != 0, b_valid)
                ),
                "semantic_miou_delta_sequential_minus_direct": sequential_miou - direct_miou,
                "direct_vs_sequential_change_rate_b_ring": ratio_changed(direct, sequential, ring_valid),
                "original_ae_roundtrip_learning_change_rate": ratio_changed(target, original_roundtrip, valid),
                "edit_a_ae_roundtrip_learning_change_rate": ratio_changed(a_result, a_roundtrip, valid),
            }
            records.append(record)
        print(f"evaluated sequential {task_index}/{len(manifest['tasks'])}", flush=True)

    metrics = [
        key for key in records[0]
        if key.endswith("rate")
        or key.endswith("in_b")
        or key.endswith("_b_ring")
        or key.endswith("_minus_direct")
    ]
    summary = {}
    for relation in ("disjoint", "overlap"):
        subset = [record for record in records if record["edit_relation"] == relation]
        summary[relation] = {"pair_count": len(subset), "block_count": len({r["spatial_block"] for r in subset}),
                             "metrics": {metric: float(np.mean([r[metric] for r in subset if r[metric] is not None]))
                                         if any(r[metric] is not None for r in subset) else None
                                         for metric in metrics},
                             "union_outside_nonzero": sum(r["union_outside_raw_changes"] != 0 for r in subset),
                             "a_minus_b_nonzero": sum(r["a_minus_b_raw_changes_after_second"] != 0 for r in subset)}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "per-pair.json", records)
    write_json(args.output / "summary.json", summary)
    with (args.output / "per-pair.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
