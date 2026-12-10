"""Repeat the three screened Town10 windows at two additional SSD model seeds."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluate_structure import CLASS_IDS, road_path
from route_audit import SETTINGS, frame_key, run_window, summarize, write_json


SEEDS = (42, 43, 44)
PAIRED_PERCENTS = (50, 25)
BASE = Path("outputs/scene-scale-diffusion/structure-consistency")
EVIDENCE = Path("methods/scene-scale-diffusion/results/structure-consistency")
MASK_INPUTS = ("observation.npy", "ground_truth.npy", "valid_mask.npy")
ROAD_ENDPOINTS = {
    "Town10_Light-000190": {
        "straight-road": ((10, 48), (117, 48), None, "connected"),
    },
    "Town10_Light-000449": {
        "through-road": ((12, 52), (115, 52), None, "connected"),
        "turn-to-branch": ((55, 50), (93, 101), None, "connected"),
        "two-branches-in-local-box": ((92, 112), (119, 112), (75, 127, 95, 125), "disconnected"),
    },
    "Town10_Medium-000670": {
        "diagonal-road": ((8, 82), (118, 45), None, "connected"),
        "junction-approach": ((8, 35), (85, 45), None, "connected"),
    },
}


def manifest_for_seed(windows, seed):
    return {"scope": "Screened Town10 seed repeats", "model_seed": seed, "thinning_seed": 0,
            "windows": windows}


def read_windows(directory):
    filenames = ("town10-confirmation-manifest.json", "town10-additional-manifest.json")
    windows = [window for file in filenames
               for window in json.loads((directory / file).read_text(encoding="utf-8"))["windows"]]
    if len(windows) != 3 or len({frame_key(window) for window in windows}) != 3:
        raise ValueError("Expected the three distinct Town10 confirmation windows")
    return windows


def validate_seed_inputs(reference, run, windows):
    checked = 0
    for window in windows:
        for pattern, percent in SETTINGS:
            name = Path(frame_key(window)) / f"{pattern}-{percent}"
            old, new = reference / name, run / name
            if not (new / "run.json").is_file():
                continue
            for filename in MASK_INPUTS:
                if (old / filename).read_bytes() != (new / filename).read_bytes():
                    raise ValueError(f"Seed change altered a fixed input: {new / filename}")
            old_log, new_log = (json.loads((path / "run.json").read_text(encoding="utf-8"))
                                for path in (old, new))
            invariant = ("checkpoint", "diffusion_steps", "batch_size", "evaluation_mask")
            if any(old_log[name] != new_log[name] for name in invariant):
                raise ValueError(f"Seed run changed the inference protocol: {new}")
            checked += 1
    return checked


def road_summary(reference, runs_by_seed, windows, *, annotations=ROAD_ENDPOINTS):
    totals = {}
    sensitivity = {}
    records = {}
    for window in windows:
        key = frame_key(window)
        original = reference / key / "original-100"
        valid = np.load(original / "valid_mask.npy", allow_pickle=False)
        target = np.load(original / "ground_truth.npy", allow_pickle=False)
        road = ((target == CLASS_IDS["road"]) & valid).any(axis=2)
        rows = {}
        for label, (start, end, bounds, expected) in annotations[key].items():
            native = road_path(road, start, end, bounds)
            if native["status"] != expected:
                raise ValueError(f"Road annotation does not match the reference: {key}/{label}")
            rows[label] = {"start_xy": start, "end_xy": end, "bounds_xyxy": bounds,
                           "reference": native, "runs": {}}
        for seed, runs in runs_by_seed.items():
            for pattern, percent in SETTINGS:
                variant = f"{pattern}-{percent}"
                path = runs / key / variant / "prediction.npy"
                if not path.is_file():
                    continue
                predicted = np.load(path, allow_pickle=False)
                predicted_road = ((predicted == CLASS_IDS["road"]) & valid).any(axis=2)
                for label, (start, end, bounds, expected) in annotations[key].items():
                    measured = road_path(predicted_road, start, end, bounds)
                    rows[label]["runs"].setdefault(seed, {})[variant] = measured
                    counts = totals.setdefault(variant, {}).setdefault(expected, {})
                    status = measured["status"]
                    counts[status] = counts.get(status, 0) + 1
                    if expected == "connected":
                        for radius in (2, 4, 8, 16):
                            outcome = (measured if radius == 2 else
                                       road_path(predicted_road, start, end, bounds, radius_cells=radius))
                            tally = sensitivity.setdefault(variant, {}).setdefault(radius * 0.4, {})
                            outcome_status = outcome["status"]
                            tally[outcome_status] = tally.get(outcome_status, 0) + 1
        records[key] = rows
    return {"annotation_scope": "Diagnostic pairs marked on reference road projections only.",
            "records": records, "counts_by_condition_and_reference_status": totals,
            "expected_connected_sensitivity_by_radius_m": sensitivity}


def seed_summary(args, windows):
    runs_by_seed = {42: args.reference, **{seed: args.runs / f"seed-{seed}" for seed in SEEDS[1:]}}
    identical_inputs = {seed: validate_seed_inputs(args.reference, path, windows)
                        for seed, path in runs_by_seed.items() if seed != 42}
    summaries = {seed: summarize(manifest_for_seed(windows, seed), path)
                 for seed, path in runs_by_seed.items()}
    per_window = []
    for slot, window in enumerate(windows):
        by_setting = {}
        for percent in PAIRED_PERCENTS:
            results_by_seed = {}
            for seed, summary in summaries.items():
                results = summary["windows"][slot]["results"]
                random, sector = (results[f"{pattern}-{percent}"] for pattern in ("random", "sector"))
                if random["status"] != "complete" or sector["status"] != "complete":
                    continue
                if random["observation_voxels"] != sector["observation_voxels"]:
                    raise ValueError("Random and sector hit counts differ")
                results_by_seed[seed] = {
                    "random_iou": random["occupancy_iou"],
                    "sector_iou": sector["occupancy_iou"],
                    "sector_minus_random_iou": sector["occupancy_iou"] - random["occupancy_iou"],
                }
            differences = [row["sector_minus_random_iou"] for row in results_by_seed.values()]
            by_setting[percent] = {
                "seeds": results_by_seed,
                "mean_difference": statistics.mean(differences) if differences else None,
                "minimum_difference": min(differences, default=None),
                "maximum_difference": max(differences, default=None),
            }
        per_window.append({**window, "paired_results": by_setting})

    campaign = {}
    for percent in PAIRED_PERCENTS:
        rows = [window["paired_results"][percent] for window in per_window]
        values = [row["sector_minus_random_iou"] for item in rows for row in item["seeds"].values()]
        complete = [item["mean_difference"] for item in rows if len(item["seeds"]) == len(SEEDS)]
        campaign[percent] = {
            "completed_window_seed_pairs": len(values),
            "negative_pairs": sum(value < 0 for value in values),
            "windows_with_all_seeds": len(complete),
            "mean_of_complete_window_means": statistics.mean(complete) if complete else None,
            "minimum_difference": min(values, default=None),
            "maximum_difference": max(values, default=None),
        }
    return {
        "scope": "Three Town10 windows; repeat seeds belong to each window and are not separate sites.",
        "seeds": SEEDS,
        "expected_new_inferences": len(windows) * len(SETTINGS) * (len(SEEDS) - 1),
        "completed_new_inferences": sum(identical_inputs.values()),
        "byte_identical_input_checks": identical_inputs,
        "paired_results": per_window,
        "campaign": campaign,
        "road_connectivity": road_summary(args.reference, runs_by_seed, windows),
        "sampling_s_new": round(sum(summaries[seed]["total_sampling_s"] for seed in SEEDS[1:]), 3),
        "per_seed": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--reference", type=Path, default=BASE / "town10-confirmation")
    parser.add_argument("--runs", type=Path, default=BASE / "town10-seed-repeats")
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-town10-confirmation"))
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    windows = read_windows(args.evidence)
    if args.stage == "run":
        if not args.upstream or not args.checkpoint:
            parser.error("Run requires --upstream and --checkpoint.")
        for seed in SEEDS[1:]:
            run_args = SimpleNamespace(data=args.data, upstream=args.upstream, checkpoint=args.checkpoint,
                                       runs=args.runs / f"seed-{seed}")
            for window in windows:
                run_window(window, run_args, manifest_for_seed(windows, seed))
        return
    if not args.report:
        parser.error("Summarize requires --report.")
    write_json(args.report, seed_summary(args, windows))


if __name__ == "__main__":
    main()
