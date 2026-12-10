"""Score the external CarlaOcc SSD pilot on a common volume and common unseen cells."""

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluate_structure import CLASS_IDS, counts, rates, read_run
from route_audit import frame_key, SETTINGS, summarize, write_json


def summarize_external(manifest, runs):
    report = summarize(manifest, runs)
    if not report["planned_runs"] or report["completed_runs"] != report["planned_runs"]:
        raise ValueError("The external pilot is incomplete")
    del report["towns"]
    states = [f"{pattern}-{percent}" for pattern, percent in SETTINGS]
    for window in report["windows"]:
        folder = runs / frame_key(window)
        original = read_run(folder / "original-100")
        valid, target = original["valid"], original["target"]
        if not valid.all():
            raise ValueError(f"Unexpected evaluation region: {folder}")
        evaluation_mask = original["run"]["evaluation_mask"]
        observed = original["observation"]
        unseen = valid & ~observed
        target_occupied = target != 0
        target_road = target == CLASS_IDS["road"]
        road_bev = (target_road & valid).any(axis=2)
        valid_bev = valid.any(axis=2)
        window["shared_valid_voxels"] = int(valid.sum())
        window["outside_original_observation_voxels"] = int(unseen.sum())
        window["original_hit_only_occupancy"] = rates(counts(observed, target_occupied, valid))
        for state in states:
            sample = read_run(folder / state)
            prediction = sample["prediction"]
            record = sample["run"]
            if record["dataset"] != "CarlaOcc external pilot" or record["evaluation_mask"] != evaluation_mask:
                raise ValueError(f"Unexpected dataset or evaluation region: {folder / state}")
            row = window["results"][state]
            row["outside_original_observation_occupancy"] = rates(counts(prediction != 0, target_occupied, unseen))
            predicted_road = prediction == CLASS_IDS["road"]
            row["outside_original_observation_road"] = rates(
                counts(predicted_road, target_road, unseen)
            )
            row["road_bev_iou"] = rates(counts((predicted_road & valid).any(axis=2), road_bev, valid_bev))["iou"]
            row["road_iou"] = next(item["iou"] for item in record["per_class_iou"]
                                   if item["id"] == CLASS_IDS["road"])
    report["evaluation_mask"] = evaluation_mask
    report["common_unseen_mask"] = "Valid voxels with no hit in the original scan, identical across variants."

    def scores(window, state):
        row = window["results"][state]
        return {
            "occupancy_iou": row["occupancy_iou"], "semantic_miou": row["semantic_miou"],
            "road_iou": row["road_iou"], "road_bev_iou": row["road_bev_iou"],
            "unseen_occupancy_iou": row["outside_original_observation_occupancy"]["iou"],
            "unseen_road_iou": row["outside_original_observation_road"]["iou"],
        }

    windows = report["windows"]
    by_state = {state: {window["frame"]: scores(window, state) for window in windows} for state in states}
    metrics = next(iter(by_state["original-100"].values())).keys()
    report["unweighted_window_means"] = {state: {metric: mean(row[metric] for row in rows.values())
                                                 for metric in metrics} for state, rows in by_state.items()}
    report["paired_sector_minus_random"] = {}
    for percent in (50, 25):
        random, sector = f"random-{percent}", f"sector-{percent}"
        differences = {frame: {metric: row[metric] - by_state[random][frame][metric] for metric in metrics}
                       for frame, row in by_state[sector].items()}
        report["paired_sector_minus_random"][str(percent)] = {
            "per_frame": differences,
            "mean": {metric: mean(row[metric] for row in differences.values()) for metric in metrics},
            "sector_lower_windows": {metric: sum(row[metric] < 0 for row in differences.values())
                                     for metric in metrics},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    write_json(args.report, summarize_external(manifest, args.runs))


if __name__ == "__main__":
    main()
