"""Select and score repeated SSD windows in the two Town07 Light spatial groups."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from plan_ssd_holdout import town07_clearance
from route_audit import SETTINGS, summarize, write_json
from screen_town10_footprints import footprint_gaps


BASE = Path("methods/scene-scale-diffusion/results/structure-consistency")
CONFIRMATION = Path("outputs/scene-scale-diffusion/structure-consistency/ssd4-town07-light/seed-42")
RUNS = Path("outputs/scene-scale-diffusion/structure-consistency/ssd4-town07-light-groups")
GROUP_SIZE = 6
CLEARANCE_M = 5.0


def select(index, registration, anchors):
    poses, gaps = town07_clearance(index, registration)
    centers, axes = poses["Light"]
    distance = np.linalg.norm(centers[:, None] - centers[anchors], axis=2)
    nearest = distance.argmin(axis=1)
    cross = footprint_gaps(centers, axes, centers[anchors], axes[anchors])
    eligible = [
        np.flatnonzero((gaps["Light"] > CLEARANCE_M) & (nearest == group)
                       & (cross[:, 1 - group] > CLEARANCE_M))
        for group in range(len(anchors))
    ]
    selected = [[anchor] for anchor in anchors]
    for _ in range(GROUP_SIZE - 1):
        for group, pool in enumerate(eligible):
            other = selected[1 - group]
            separate = footprint_gaps(centers[pool], axes[pool], centers[other], axes[other]).min(axis=1)
            distances = np.linalg.norm(centers[pool, None] - centers[selected[group]], axis=2).min(axis=1)
            allowed = (separate > CLEARANCE_M) & (distances > 0) & ~np.isin(pool, selected[group])
            if not allowed.any():
                raise ValueError(f"Not enough separated candidates for group {anchors[group]:06d}")
            selected[group].append(int(pool[np.argmax(np.where(allowed, distances, -np.inf))]))
    windows = [
        {"sequence": "Town07_Light", "frame": f"{frame:06d}", "split": "val",
         "spatial_group": f"{anchors[group]:06d}", "reuse_reference": frame == anchors[group],
         "distance_from_group_anchor_m": round(float(distance[frame, group]), 3),
         "minimum_prior_footprint_gap_m": round(float(gaps["Light"][frame]), 3)}
        for group, frames in enumerate(selected) for frame in frames
    ]
    gap = footprint_gaps(centers[selected[0]], axes[selected[0]], centers[selected[1]], axes[selected[1]])
    return {"scope": "Town07 Light only: two spatial groups, six correlated positions within each.",
            "model_seed": 42, "thinning_seed": 0, "between_groups_minimum_gap_m": round(float(gap.min()), 3),
            "selection": "Nearest anchor group, then maximize distance from previous same-group positions.",
            "windows": windows}


def results(manifest, runs, reference):
    groups = {}
    all_rows = []
    for window in manifest["windows"]:
        location = reference if window["reuse_reference"] else runs
        row = summarize({**manifest, "windows": [window]}, location)["windows"][0]
        if any(value["status"] != "complete" for value in row["results"].values()):
            raise ValueError(f"Missing outputs for {window['frame']}")
        all_rows.append(row)
    for group in dict.fromkeys(row["spatial_group"] for row in all_rows):
        windows = [row for row in all_rows if row["spatial_group"] == group]
        comparisons = {}
        class_comparisons = {}
        for percent in (50, 25):
            diffs = []
            by_class = {name: [] for name in ("Road", "Building", "Vehicle")}
            for row in windows:
                random, sector = (row["results"][f"{pattern}-{percent}"] for pattern in ("random", "sector"))
                if random["observation_voxels"] != sector["observation_voxels"]:
                    raise ValueError(f"Hit counts mismatch on frame {row['frame']}")
                diffs.append(sector["occupancy_iou"] - random["occupancy_iou"])
                for name, values in by_class.items():
                    baseline, contiguous = random["classes"][name], sector["classes"][name]
                    if baseline is not None and contiguous is not None:
                        values.append(contiguous - baseline)
            comparisons[percent] = {"mean_difference": mean(diffs), "min_difference": min(diffs),
                                     "max_difference": max(diffs), "sector_below_random": sum(x < 0 for x in diffs),
                                     "comparisons": len(diffs)}
            class_comparisons[percent] = {
                name: {"mean_difference": mean(values) if values else None, "comparisons": len(values)}
                for name, values in by_class.items()
            }
        groups[group] = {"windows": windows, "occupancy_iou_sector_minus_random": comparisons,
                         "class_iou_sector_minus_random": class_comparisons}
    new_count = sum(not window["reuse_reference"] for window in all_rows) * len(SETTINGS)
    return {"scope": manifest["scope"], "window_count": len(all_rows), "spatial_group_count": len(groups),
            "new_inferences_completed": new_count, "reused_inferences": len(all_rows) * len(SETTINGS) - new_count,
            "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "summarize"))
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--registration", type=Path, default=BASE / "multiframe-registration.json")
    parser.add_argument("--anchors", type=Path, default=BASE / "ssd4-town07-light-manifest.json")
    parser.add_argument("--manifest", type=Path, default=BASE / "ssd4-town07-light-groups-manifest.json")
    parser.add_argument("--new-manifest", type=Path, default=RUNS / "new-manifest.json")
    parser.add_argument("--reference", type=Path, default=CONFIRMATION)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--report", type=Path, default=BASE / "ssd4-town07-light-groups-results.json")
    args = parser.parse_args()
    if args.stage == "plan":
        if args.manifest.exists():
            design = json.loads(args.manifest.read_text(encoding="utf-8"))
        else:
            reg = json.loads(args.registration.read_text(encoding="utf-8"))
            anchors = json.loads(args.anchors.read_text(encoding="utf-8"))
            design = select(args.index, reg, [int(row["frame"]) for row in anchors["windows"]])
            write_json(args.manifest, design)
        write_json(args.new_manifest, {**design, "windows": [row for row in design["windows"]
                                                              if not row["reuse_reference"]]})
    else:
        design = json.loads(args.manifest.read_text(encoding="utf-8"))
        write_json(args.report, results(design, args.runs, args.reference))


if __name__ == "__main__":
    main()
