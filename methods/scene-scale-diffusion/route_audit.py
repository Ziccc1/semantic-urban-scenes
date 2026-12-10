"""Run a six-route SSD audit with conservative within-sequence separation."""

import argparse
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPLIT_BY_TOWN = {"Town07": "val", "Town10": "test"}
ANCHORS = {
    "Town07_Heavy": (0,),
    "Town07_Medium": (0,),
    "Town07_Light": (0,),
    "Town10_Heavy": (0, 600),
    "Town10_Medium": (0, 900),
    "Town10_Light": (300, 1200),
}
SETTINGS = (("original", 100), ("random", 50), ("sector", 50), ("random", 25), ("sector", 25))
WINDOW_DIAGONAL = float(np.hypot(51.2, 51.2))


def select_windows(index):
    windows = []
    for sequence, anchors in sorted(ANCHORS.items()):
        poses = np.loadtxt(index / f"{sequence}-poses.txt")
        if poses.shape[1] != 12 or max(anchors) >= len(poses):
            raise ValueError(f"Unexpected pose table for {sequence}")
        positions = poses[:, [3, 7]]
        inventory = json.loads((index / f"{sequence}-frames.json").read_text(encoding="utf-8"))
        if not np.isfinite(positions).all() or f"/{sequence}/" not in inventory["scene"]:
            raise ValueError(f"Invalid pose table or frame inventory for {sequence}")
        available = np.array(sorted(map(int, inventory["frames"])))
        distances = np.linalg.norm(positions[available, None] - positions[list(anchors)], axis=2).min(axis=1)
        eligible = distances > WINDOW_DIAGONAL
        if not eligible.any():
            raise ValueError(f"No separated paired frame for {sequence}")
        selected = int(distances.argmax())
        windows.append({
            "sequence": sequence,
            "frame": f"{available[selected]:06d}",
            "split": SPLIT_BY_TOWN[sequence.split("_")[0]],
            "anchor_frames": [f"{frame:06d}" for frame in anchors],
            "minimum_anchor_distance_m": round(float(distances[selected]), 3),
            "eligible_paired_frames": int(eligible.sum()),
        })
    return {
        "scope": "Six-route audit. Distances are within each sequence; spatial overlap across sequences is unverified.",
        "selection": "From paired frames, maximize distance to the nearest anchor; tie-break by earliest frame.",
        "minimum_separation_m": WINDOW_DIAGONAL,
        "model_seed": 42,
        "thinning_seed": 0,
        "windows": windows,
    }


def frame_key(window):
    return f"{window['sequence']}-{window['frame']}"


def fetch_window(window, data_dir):
    output = data_dir / frame_key(window)
    if not (output / "frame.json").is_file():
        subprocess.run([
            sys.executable, "-B", str(HERE / "fetch_completion_frame.py"),
            "--split", window["split"], "--sample", f"{window['sequence']}/{window['frame']}",
            "--output", str(output),
        ], check=True)


def run_window(window, args, manifest):
    output = args.runs / frame_key(window)
    output.mkdir(parents=True, exist_ok=True)
    for pattern, percent in SETTINGS:
        variant = output / f"{pattern}-{percent}"
        if (variant / "run.json").is_file():
            record = json.loads((variant / "run.json").read_text(encoding="utf-8"))
            if (record["seed"] != manifest["model_seed"] or record["observation_pattern"] != pattern
                    or record["observation_percent"] != percent
                    or record["checkpoint"] != args.checkpoint.name):
                raise ValueError(f"Existing output does not match the manifest: {variant}")
            continue
        with variant.with_suffix(".log").open("wb") as log:
            subprocess.run([
                sys.executable, "-B", str(HERE / "complete_scene.py"),
                "--upstream", str(args.upstream), "--checkpoint", str(args.checkpoint),
                "--frame-dir", str(args.data / frame_key(window)), "--output", str(variant),
                "--seed", str(manifest["model_seed"]), "--observation-percent", str(percent),
                "--observation-pattern", "random" if pattern == "original" else pattern,
                "--thinning-seed", str(manifest["thinning_seed"]),
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Completed {variant}", flush=True)


def summarize(manifest, runs):
    collected = []
    for window in manifest["windows"]:
        variants = {}
        original_observation = original_valid = original_target = None
        for pattern, percent in SETTINGS:
            name = f"{pattern}-{percent}"
            folder = runs / frame_key(window) / name
            run_path = folder / "run.json"
            if not run_path.is_file():
                variants[name] = {"status": "missing"}
                continue
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if (run["frame"]["frame"] != window["frame"]
                    or f"/{window['sequence']}/" not in run["frame"]["scene"]
                    or run["seed"] != manifest["model_seed"] or run["observation_percent"] != percent
                    or run["observation_pattern"] != pattern
                    or (percent < 100 and run["thinning_seed"] != manifest["thinning_seed"])):
                raise ValueError(f"Unexpected run metadata: {run_path}")
            observation = np.load(folder / "observation.npy", allow_pickle=False).astype(bool)
            valid = np.load(folder / "valid_mask.npy", allow_pickle=False)
            target = np.load(folder / "ground_truth.npy", allow_pickle=False)
            prediction = np.load(folder / "prediction.npy", allow_pickle=False)
            unknown = valid & ~observation
            predicted_occupied, actual_occupied = prediction != 0, target != 0
            recovered = int((unknown & predicted_occupied & actual_occupied).sum())
            missed = int((unknown & ~predicted_occupied & actual_occupied).sum())
            spurious = int((unknown & predicted_occupied & ~actual_occupied).sum())
            free_unknown = int((unknown & ~actual_occupied).sum())
            variants[name] = {
                "status": "complete",
                "observation_voxels": int(observation.sum()),
                "occupancy_iou": run["occupancy_iou"],
                "semantic_miou": run["semantic_miou"],
                "observed_empty_conflicts": int((valid & observation & (prediction == 0)).sum()),
                "unknown_occupancy_recall": recovered / (recovered + missed) if recovered + missed else None,
                "unknown_false_positive_rate": spurious / free_unknown if free_unknown else None,
                "elapsed_s": run["elapsed_s"],
                "peak_allocated_mib": run["peak_allocated_mib"],
                "classes": {row["name"]: row["iou"] for row in run["per_class_iou"]},
            }
            if percent == 100:
                original_observation, original_valid, original_target = observation, valid, target
            elif (original_observation is None or not np.array_equal(valid, original_valid)
                  or not np.array_equal(target, original_target)
                  or (observation & ~original_observation).any()
                  or observation.sum() != max(1, original_observation.sum() * percent // 100)):
                raise ValueError(f"Unpaired observation or evaluation mask: {run_path}")
        collected.append({**window, "results": variants})
    towns = {}
    for town in SPLIT_BY_TOWN:
        windows = [window for window in collected if window["sequence"].startswith(town + "_")]
        comparisons = {}
        for percent in (50, 25):
            paired = [(window["results"][f"random-{percent}"], window["results"][f"sector-{percent}"])
                      for window in windows]
            differences = [sector["occupancy_iou"] - random["occupancy_iou"] for random, sector in paired
                           if random["status"] == sector["status"] == "complete"]
            comparisons[str(percent)] = {
                "paired_windows": len(differences),
                "mean_sector_minus_random_occupancy_iou": statistics.mean(differences) if differences else None,
                "per_window_differences": differences,
            }
        towns[town] = comparisons
    completed = [row for window in collected for row in window["results"].values()
                 if row["status"] == "complete"]
    return {
        "scope": manifest["scope"],
        "planned_runs": len(collected) * len(SETTINGS),
        "completed_runs": len(completed),
        "total_sampling_s": round(sum(row["elapsed_s"] for row in completed), 3),
        "peak_allocated_mib": max((row["peak_allocated_mib"] for row in completed), default=None),
        "windows": collected,
        "towns": towns,
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "fetch", "run", "summarize"))
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-route-audit"))
    parser.add_argument("--runs", type=Path, default=Path("outputs/scene-scale-diffusion/structure-consistency/route-audit"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.stage == "select":
        if args.manifest.exists():
            parser.error("Select a new manifest path to keep existing sample choices frozen.")
        write_json(args.manifest, select_windows(args.index))
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.stage == "fetch":
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda window: fetch_window(window, args.data), manifest["windows"]))
    elif args.stage == "run":
        if not args.upstream or not args.checkpoint:
            parser.error("Run requires --upstream and --checkpoint.")
        for window in manifest["windows"]:
            run_window(window, args, manifest)
    else:
        if not args.report:
            parser.error("Summarize requires --report.")
        write_json(args.report, summarize(manifest, args.runs))


if __name__ == "__main__":
    main()
