#!/usr/bin/env python3
"""Export one frozen SC-2/SC-3 case to the shared voxel web viewer."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_sample import mapping, state, write  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", type=Path, required=True)
    parser.add_argument("--originals", type=Path, nargs=3, required=True)
    parser.add_argument("--corrected", type=Path, nargs=3, required=True)
    parser.add_argument("--bounds", type=int, nargs=6, metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"), required=True)
    parser.add_argument("--semantic-kitti-yaml", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--ae-checkpoint-name", required=True)
    parser.add_argument("--ae-checkpoint-sha256", required=True)
    parser.add_argument("--max-display-points", type=int, default=120000)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("output directory must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    lut, labels = mapping(args.semantic_kitti_yaml)
    states = [state(args.condition, args.output, "condition", "condition", lut, args.max_display_points)]
    for seed, native in enumerate(args.originals):
        states.append(state(native, args.output, f"original-seed-{seed:04d}", "output", lut, args.max_display_points))
    for seed, native in enumerate(args.corrected):
        states.append(state(native, args.output, f"corrected-seed-{seed:04d}", "output", lut, args.max_display_points))
    source = args.output / "source"; source.mkdir(exist_ok=True)
    shutil.copyfile(args.protocol, source / "formal-manifest.json")
    shutil.copyfile(Path(__file__).resolve().parent / "configs/semkitti-paper.json",
                    source / "semkitti-paper.json")
    rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    selected = [row for row in rows if row["sample_id"] == args.sample_id and row["mask_id"] == "boundary"]
    write(source / "run.json", {
        "task": "formal-local-editing", "sample_id": args.sample_id, "mask_id": "boundary",
        "seeds": [0, 1, 2], "diffusion_steps": 100, "jump": 20, "resampling": 5,
        "metrics": selected,
        "diffusion_checkpoint": {"name": args.checkpoint_name, "sha256": args.checkpoint_sha256},
        "autoencoder_checkpoint": {"name": args.ae_checkpoint_name, "sha256": args.ae_checkpoint_sha256}
    })
    write(source / "export.json", {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "exporter": "methods/semcity/export_local_editing_sample.py",
        "native_files_retained_in_full": True, "display_only_thinning": True,
        "max_display_points": args.max_display_points
    })
    x0, x1, y0, y1, z0, z1 = args.bounds
    minimum = [0.0, -25.6, -2.0]
    region_min = [minimum[0] + x0 * .2, minimum[1] + y0 * .2, minimum[2] + z0 * .2]
    region_max = [minimum[0] + x1 * .2, minimum[1] + y1 * .2, minimum[2] + z1 * .2]
    write(args.output / "manifest.json", {
        "schema_version": "1.0", "method": "semcity", "sample_id": args.sample_id,
        "task": "formal-local-editing",
        "provenance": {"dataset": "SemanticKITTI sequence 08", "code_version": "5d317202a662df312a8db8f919ae436e5573e03b",
            "weights": {"name": args.checkpoint_name, "sha256": args.checkpoint_sha256},
            "autoencoder": {"name": args.ae_checkpoint_name, "sha256": args.ae_checkpoint_sha256},
            "config_path": "source/semkitti-paper.json", "protocol_path": "source/formal-manifest.json",
            "log_path": "source/run.json"},
        "coordinates": {"unit": "m", "handedness": "right", "up": "+Z", "grid_min_xyz": minimum,
            "extent_xyz": [51.2, 51.2, 6.4], "conversion": "center = grid_min + (index_xyz + 0.5) * 0.2"},
        "labels": labels, "states": states,
        "regions": [{"id": "formal-boundary-mask", "state_id": "condition", "role": "mask",
            "min_xyz": region_min, "max_xyz": region_max,
            "native_bounds_half_open_xyz": [[x0, x1], [y0, y1], [z0, z1]]}]
    })
    print(args.output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
