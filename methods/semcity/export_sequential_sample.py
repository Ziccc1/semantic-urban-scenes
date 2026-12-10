#!/usr/bin/env python3
"""Export one frozen SC-4 overlap pair for the shared voxel viewer."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_sample import mapping, state, write  # noqa: E402


def region(identifier, bounds, color):
    minimum = [0.0, -25.6, -2.0]
    low = [minimum[i] + bounds[i][0] * .2 for i in range(3)]
    high = [minimum[i] + bounds[i][1] * .2 for i in range(3)]
    return {"id": identifier, "role": "mask", "color": color, "min_xyz": low,
            "max_xyz": high, "native_bounds_half_open_xyz": bounds}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", type=Path, required=True)
    parser.add_argument("--edit-a", type=Path, required=True)
    parser.add_argument("--direct-b", type=Path, required=True)
    parser.add_argument("--a-then-b", type=Path, required=True)
    parser.add_argument("--semantic-kitti-yaml", type=Path, required=True)
    parser.add_argument("--sequential-manifest", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--pair-index", type=int, required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--ae-checkpoint-name", required=True)
    parser.add_argument("--ae-checkpoint-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("output directory must be empty")
    protocol = json.loads(args.sequential_manifest.read_text(encoding="utf-8"))
    task = next(item for item in protocol["tasks"]
                if item["sample_id"] == args.sample_id and item["edit_relation"] == "overlap")
    metric_rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    metrics = next(item for item in metric_rows
                   if item["sample_id"] == args.sample_id and item["edit_relation"] == "overlap"
                   and item["pair_index"] == args.pair_index)
    args.output.mkdir(parents=True, exist_ok=True); lut, labels = mapping(args.semantic_kitti_yaml)
    natives = [("condition", "condition", args.condition), ("edit-a", "output", args.edit_a),
               ("direct-b", "output", args.direct_b), ("a-then-b", "output", args.a_then_b)]
    states = [state(path, args.output, identifier, role, lut, 120000)
              for identifier, role, path in natives]
    source = args.output / "source"; source.mkdir(exist_ok=True)
    shutil.copyfile(args.sequential_manifest, source / "sequential-manifest.json")
    shutil.copyfile(Path(__file__).resolve().parent / "configs/semkitti-paper.json",
                    source / "semkitti-paper.json")
    write(source / "run.json", {"task": "sequential-overlap", "sample_id": args.sample_id,
          "pair_index": args.pair_index, "seed_a": metrics["seed_a"], "seed_b": metrics["seed_b"],
          "diffusion_steps": 100, "jump": 20, "resampling": 5, "metrics": metrics,
          "diffusion_checkpoint": {"name": args.checkpoint_name, "sha256": args.checkpoint_sha256},
          "autoencoder_checkpoint": {"name": args.ae_checkpoint_name, "sha256": args.ae_checkpoint_sha256}})
    write(args.output / "manifest.json", {
        "schema_version": "1.0", "method": "semcity", "sample_id": args.sample_id,
        "task": "sequential-overlap",
        "provenance": {"dataset": "SemanticKITTI sequence 08", "code_version": "5d317202a662df312a8db8f919ae436e5573e03b",
            "weights": {"name": args.checkpoint_name, "sha256": args.checkpoint_sha256},
            "autoencoder": {"name": args.ae_checkpoint_name, "sha256": args.ae_checkpoint_sha256},
            "config_path": "source/semkitti-paper.json", "protocol_path": "source/sequential-manifest.json",
            "log_path": "source/run.json"},
        "coordinates": {"unit": "m", "handedness": "right", "up": "+Z",
            "grid_min_xyz": [0, -25.6, -2], "extent_xyz": [51.2, 51.2, 6.4],
            "conversion": "center = grid_min + (index_xyz + 0.5) * 0.2"},
        "labels": labels, "states": states,
        "regions": [region("mask-a", task["mask_a_half_open_xyz"], "#2364AA"),
                    region("mask-b", task["mask_b_half_open_xyz"], "#D1495B")],
    })
    print(args.output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
