#!/usr/bin/env python3
"""Audit all fixed-seed native generations for coverage and collapse."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from common import GRID_SHAPE, ROOT, sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.generation / "generation_index.json").read_text())
    if (index.get("seed_first"), index.get("seed_last"), index.get("sample_count")) != (0, 814, 815):
        raise RuntimeError("Formal generation index must contain exactly seeds 0..814")
    cfg = yaml.safe_load((ROOT / "dataset/semantic-kitti.yaml").read_text())
    lut = np.full(max(cfg["learning_map"]) + 1, 255, dtype=np.uint16)
    for raw, learned in cfg["learning_map"].items():
        lut[raw] = learned

    digests = []
    union = set()
    per_sample_classes = []
    occupied_counts = []
    for expected_seed, record in enumerate(index["samples"]):
        if record.get("seed") != expected_seed:
            raise RuntimeError(f"Generation index seed order mismatch at {expected_seed}")
        path = args.generation / record["path"]
        digest = sha256(path)
        if digest != record.get("sha256"):
            raise RuntimeError(f"Hash mismatch: {path}")
        raw = np.fromfile(path, dtype=np.uint16)
        if raw.size != np.prod(GRID_SHAPE) or raw.max(initial=0) >= len(lut):
            raise RuntimeError(f"Malformed generated volume: {path}")
        learned = lut[raw]
        classes = sorted(int(value) for value in np.unique(learned) if 0 < value < 20)
        if not classes:
            raise RuntimeError(f"Empty/mode-collapsed generated volume: {path}")
        digests.append(digest)
        union.update(classes)
        per_sample_classes.append(len(classes))
        occupied_counts.append(int(np.count_nonzero((learned > 0) & (learned < 20))))

    unique_count = len(set(digests))
    missing_classes = sorted(set(range(1, 20)) - union)
    if unique_count != 815:
        raise RuntimeError(f"Duplicate full-volume outputs indicate collapse: {unique_count}/815 unique")
    if missing_classes:
        raise RuntimeError(f"Generated suite misses SemanticKITTI classes: {missing_classes}")
    write_json(args.output, {
        "schema_version": 1,
        "sample_count": 815,
        "unique_native_sha256_count": unique_count,
        "all_samples_nonempty": True,
        "semantic_class_union": sorted(union),
        "missing_semantic_classes": missing_classes,
        "classes_per_sample": {"minimum": min(per_sample_classes), "maximum": max(per_sample_classes),
                               "mean": float(np.mean(per_sample_classes))},
        "occupied_voxels_per_sample": {"minimum": min(occupied_counts), "maximum": max(occupied_counts),
                                        "mean": float(np.mean(occupied_counts))},
        "no_exact_duplicate_outputs": True,
        "full_class_coverage": True,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
