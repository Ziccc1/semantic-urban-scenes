#!/usr/bin/env python3
"""Merge five deterministic RePaint shard reports and recheck protection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import GRID_SHAPE, sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inpainting", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    reports = []
    for index in range(args.num_shards):
        path = args.inpainting / f"inpainting_shard_{index:02d}.json"
        if not path.is_file(): raise RuntimeError(f"Missing inpainting shard: {path}")
        report = json.loads(path.read_text())
        if report.get("num_shards") != args.num_shards or report.get("shard_index") != index:
            raise RuntimeError(f"Mismatched inpainting shard metadata: {path}")
        reports.append(report)
    signatures = {(report["condition"], report["condition_sha256"],
                   tuple(map(tuple, report["mask_half_open_xyz"])),
                   tuple(sorted(report["repaint"].items()))) for report in reports}
    if len(signatures) != 1: raise RuntimeError("Inpainting shards used different conditions or schedules")
    condition_name, condition_hash, bounds, repaint_items = signatures.pop()
    condition_path = Path(condition_name)
    if sha256(condition_path) != condition_hash: raise RuntimeError("Condition hash changed")
    condition = np.fromfile(condition_path,dtype=np.uint16).reshape(GRID_SHAPE)
    mask = np.zeros(GRID_SHAPE,bool); mask[92:127,107:126,0:32] = True
    records = sorted((sample for report in reports for sample in report["samples"]),key=lambda x:x["seed"])
    if [record["seed"] for record in records] != list(range(5)):
        raise RuntimeError("Inpainting shards must cover seeds 0..4 exactly once")
    for record in records:
        path = args.inpainting / record["path"]
        result = np.fromfile(path,dtype=np.uint16).reshape(GRID_SHAPE)
        outside = int(np.count_nonzero((result != condition) & ~mask))
        inside = int(np.count_nonzero((result != condition) & mask))
        if sha256(path) != record["sha256"] or outside != 0 or record["outside_changed_voxels"] != 0 or inside != record["inside_changed_voxels"] or inside == 0:
            raise RuntimeError(f"Protected-region/hash failure: {path}")
    if len({record["sha256"] for record in records}) != 5:
        raise RuntimeError("Inpainting seeds produced duplicate full-volume outputs")
    write_json(args.inpainting/"inpainting_index.json",{"condition":condition_name,
        "condition_sha256":condition_hash,"mask_half_open_xyz":[list(value) for value in bounds],
        "repaint":dict(repaint_items),"num_shards":args.num_shards,"samples":records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
