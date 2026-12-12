"""Verify the generated S1/S2/S3 chain and its official four-tile fusion."""

import json
import argparse
from pathlib import Path

import numpy as np

from export_pdd import read_native, write_json
from run_pdd import sha256

ROOT = Path(__file__).resolve().parent
SHAPES = ((32, 32, 4), (64, 64, 8), (256, 256, 16))
SOURCE_OFFSETS = ((0, 128), (120, 128), (0, 8), (120, 8))
FUSION_OFFSETS = ((0, 120), (120, 120), (0, 0), (120, 0))


def dense(path, shape):
    data = read_native(path, shape, set(range(1, 11)))
    array = np.zeros(shape, dtype=np.uint8)
    array[tuple(data[:, 1:].T)] = data[:, 0]
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suffix = "20261126" if args.seed == 20261015 else f"seed{args.seed}"
    runs = [ROOT / "runs" / f"{stage}-{suffix}" for stage in ("s1", "s2", "s3")]
    outputs = [run / "generated/sample" for run in runs]
    files = [outputs[0] / "Generated/result_0.txt", outputs[1] / "Generated/result_0_0.txt",
             outputs[2] / "GeneratedFusion/merged_0.txt"]
    grids = [dense(path, shape) for path, shape in zip(files, SHAPES)]
    for index in (1, 2):
        metrics = json.loads((runs[index] / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["seed"] == args.seed
        assert metrics["exit_code"] == 0 and not metrics["missing_outputs"]
        copied = list((runs[index] / "condition").glob("*.txt"))
        assert len(copied) == 1
        assert sha256(copied[0]) == sha256(files[index - 1]) == metrics["condition_sha256"]
    assert np.array_equal(dense(outputs[1] / "PrevSceneContext/prev_0_0.txt", SHAPES[0]), grids[0])

    expected = np.zeros(SHAPES[2], dtype=np.uint8)
    coverage = np.zeros(SHAPES[2][:2], dtype=bool)
    tiles = []
    for index, ((sx, sy), (fx, fy)) in enumerate(zip(SOURCE_OFFSETS, FUSION_OFFSETS)):
        condition = dense(outputs[2] / f"PrevSceneContext/prev_0_{index}.txt", (32, 32, 8))
        assert np.array_equal(condition, grids[1][sx // 4:sx // 4 + 32, sy // 4:sy // 4 + 32])
        tile = dense(outputs[2] / f"Generated/result_0_{index}.txt", (128, 128, 16))
        region = expected[fx:fx + 128, fy:fy + 128]
        region[:] = np.where(region != 0, region, tile)
        coverage[fx:fx + 128, fy:fy + 128] = True
        tiles.append({"index": index, "source_min_xy": [sx, sy], "fusion_min_xy": [fx, fy],
                      "occupied": int(np.count_nonzero(tile))})
    assert np.array_equal(expected, grids[2])
    report = {
        "verified": True, "seed": args.seed,
        "stages": [{"stage": stage, "shape_xyz": list(shape), "occupied": int(np.count_nonzero(grid)),
                    "labels": {str(int(label)): int(count) for label, count in
                               zip(*np.unique(grid[grid != 0], return_counts=True))},
                    "output_sha256": sha256(path)}
                   for stage, shape, grid, path in zip(("s1", "s2", "s3"), SHAPES, grids, files)],
        "condition_chain_and_discard_fusion_verified": True, "tiles": tiles,
        "fine_generated_xy_cells": int(coverage.sum()),
        "fine_uncovered_xy_cells": int((~coverage).sum()),
        "fine_display_index_offset_xyz": [0, 8, 0],
        "fine_source_coverage_xy": {"min_inclusive": [0, 8], "max_exclusive": [248, 256]},
        "note": "Fine native fusion is shifted by -8 in Y relative to the source condition. "
                "Use +8 for common-coordinate display. The default implementation leaves "
                "8-cell strips outside its generated coverage.",
    }
    output = args.output or ROOT / "runs" / (
        "scale-chain-verification-20261126.json" if args.seed == 20261015
        else f"scale-chain-verification-seed{args.seed}.json")
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
