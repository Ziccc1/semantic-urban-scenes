"""Compare +X repair on the first, cached output of each of the 17 development cases."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from abc_step import MIN_MISSING_RUN_COLUMNS, check_roads
from road_repair_geometry import BUILDINGS, PIXEL_M, SEAM, SIZE, footprint, stitch
from road_repair_inference import GENERATED_CONTEXT, editable_band, repair_arrays
from road_repair_model import load_model


def visualize(examples, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("First decoded output", "Rule", "U-Net", "Nine-candidate diffusion")
    fig, axes = plt.subplots(len(examples), 4, figsize=(14, 2.6 * len(examples)),
                             squeeze=False, layout="constrained")
    for row, (sample, previous, building, methods, details) in zip(axes, examples):
        road = [np.isfinite(stitch(previous, layer)) for layer in methods]
        blocked = stitch(np.zeros_like(building), building)
        missing = np.flatnonzero(road[0][SEAM] & ~road[0][SEAM - 1])
        left, right = max(0, missing.min() - 18), min(SIZE, missing.max() + 19)
        for ax, title, mask, stats in zip(row, labels, road, details):
            rgb = np.full((*mask.shape, 3), (28, 36, 47), dtype=np.uint8)
            rgb[blocked] = (79, 86, 99)
            rgb[mask] = (235, 237, 229)
            rgb[mask & ~road[0]] = (67, 193, 161)
            rgb[~mask & road[0]] = (235, 84, 99)
            ax.imshow(rgb[:, left:right], interpolation="nearest")
            ax.axhline(SEAM - .5, color="white", alpha=.75, ls="--", lw=.75)
            ax.set_title(f"{title}\n{stats['missing_columns']} missing columns")
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"Frame {sample.rsplit('/', 1)[-1]}")
    fig.supxlabel("Teal added road   ·   Red removed road   ·   Gray first-output building   ·   Dashed seam")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, threshold = load_model(args.checkpoint, device)
    # Warm inference once at the production band size. Timings include postprocessing.
    with torch.inference_mode():
        model(torch.zeros((1, 6, 64, SIZE), device=device)).cpu()
    samples = json.loads((args.batch / "state.json").read_text())["samples"]
    records, examples = [], []
    for sample, stages in samples.items():
        repair = stages.get("repair", {})
        if repair.get("status") != "done":
            continue
        attempt = Path(repair["directory"]).parents[2].name
        step = args.batch / "attempts" / attempt / "outputs/visualizations/seed_0/scene_0_step_1"
        with np.load(step / "candidates/first/evidence.npz") as archive:
            previous, generated = archive["previous"], archive["candidate"]
        buildings = np.zeros((SIZE, SIZE), dtype=bool)
        objects = np.load(step / "candidates/first/layout.npy", allow_pickle=True).item()["objs"]
        for obj in objects:
            if obj["name"] in BUILDINGS:
                footprint(buildings, obj["vertices"], x_offset=32)

        rule, rule_record = repair_arrays(previous, generated, buildings, "rule")
        unet, unet_record = repair_arrays(previous, generated, buildings, "unet", model, threshold, device)
        diffusion = repair["steps"][0]
        before = diffusion["first"]
        if unet_record["before"]["missing_columns"] != before["missing_columns"]:
            raise ValueError(f"Cached baseline differs from the raster evidence for {sample}")
        with np.load(step / "road.npz") as archive:
            selected = archive["adopted"]
        _, runs = check_roads(previous[-1], generated[-1])
        common_edit = np.zeros((SIZE, SIZE), dtype=bool)
        common_edit[GENERATED_CONTEXT] = editable_band(runs)[:SEAM]
        road_changes = {}
        for name, layer in (("rule", rule), ("unet", unet), ("diffusion", selected)):
            changed = np.isfinite(layer) ^ np.isfinite(generated[-1])
            road_changes[name] = {"road_mask_changed_cells": int(changed.sum()),
                                  "common_protected_road_mask_changed_cells": int((changed & ~common_edit).sum())}
        records.append({"sample": sample, "none": before, "rule": rule_record, "unet": unet_record,
                        "diffusion": diffusion["final"], "diffusion_selected": diffusion["selected"],
                        "diffusion_extra_calls": diffusion["calls"] - 1,
                        "diffusion_extra_candidate_seconds": sum(c["seconds"] for c in diffusion["candidates"]),
                        "road_changes": road_changes})
        examples.append((sample, previous[-1], buildings, (generated[-1], rule, unet, selected),
                         (before, rule_record["after"], unet_record["after"], diffusion["final"])))
    if not records:
        raise ValueError("No completed first-step repairs found in this batch")

    comparison = []
    for row in records:
        summary = {"sample": row["sample"]}
        for name in ("none", "rule", "unet", "diffusion"):
            stats = row[name]["after"] if name in ("rule", "unet") else row[name]
            for key, value in stats.items():
                summary[f"{name}_{key}"] = value
        for name in ("rule", "unet"):
            for key in ("reason", "seconds", "protected_changes", "new_building_overlap", "blocked_merge_components"):
                summary[f"{name}_{key}"] = row[name].get(key)
        for name, changes in row["road_changes"].items():
            for key, value in changes.items():
                summary[f"{name}_{key}"] = value
        summary["diffusion_extra_calls"] = row["diffusion_extra_calls"]
        comparison.append(summary)
    with (args.output / "first_step_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)
    aggregates = {}
    trigger_m = MIN_MISSING_RUN_COLUMNS * PIXEL_M
    for name in ("none", "rule", "unet", "diffusion"):
        cols = [row[f"{name}_missing_columns"] for row in comparison]
        gaps = [row[f"{name}_longest_missing_run_m"] for row in comparison]
        metrics = {"missing_columns": sum(cols), "median_gap_m": float(np.median(gaps)),
                   "cases_below_trigger_gap": sum(gap < trigger_m for gap in gaps),
                   "improved_cases": sum(col < row["none_missing_columns"] for col, row in zip(cols, comparison))}
        if name != "none":
            for key in records[0]["road_changes"][name]:
                metrics[key] = sum(row["road_changes"][name][key] for row in records)
        if name in ("rule", "unet"):
            timings = [row[name]["seconds"] for row in records]
            metrics["median_ms"] = float(np.median(timings) * 1000)
            metrics["p95_ms"] = float(np.percentile(timings, 95) * 1000)
            for key in ("protected_changes", "new_building_overlap", "blocked_merge_components"):
                metrics[key] = sum(row[name].get(key, 0) for row in records)
        aggregates[name] = metrics
    aggregates["diffusion"]["extra_calls"] = sum(row["diffusion_extra_calls"] for row in records)
    aggregates["diffusion"]["historical_extra_candidate_seconds"] = sum(
        row["diffusion_extra_candidate_seconds"] for row in records)
    for key, limit in (("unet_then_cached_diffusion", float("inf")),
                       ("unet_below_trigger_then_cached_diffusion", trigger_m)):
        accept = [row["unet"]["adopted"] and row["unet"]["after"]["longest_missing_run_m"] < limit
                  for row in records]
        fallback = [row["unet"]["after"] if use_unet else row["diffusion"]
                    for row, use_unet in zip(records, accept)]
        aggregates[key] = {
            "missing_columns": sum(item["missing_columns"] for item in fallback),
            "median_gap_m": float(np.median([item["longest_missing_run_m"] for item in fallback])),
            "cases_below_trigger_gap": sum(item["longest_missing_run_m"] < trigger_m for item in fallback),
            "lightweight_only_cases": sum(accept),
            "extra_calls": sum(row["diffusion_extra_calls"] for row, use_unet in zip(records, accept) if not use_unet),
        }
    by_original_gap = []
    for minimum, maximum in ((1, 2), (2, 4), (4, float("inf"))):
        group = [row for row in records if minimum <= row["none"]["longest_missing_run_m"] < maximum]
        by_original_gap.append({
            "min_m": minimum, "max_exclusive_m": maximum if np.isfinite(maximum) else None,
            "cases": len(group), "unet_improved": sum(row["unet"]["adopted"] for row in group),
            "unet_below_trigger_gap": sum(row["unet"]["after"]["longest_missing_run_m"] < trigger_m for row in group),
            "diffusion_below_trigger_gap": sum(row["diffusion"]["longest_missing_run_m"] < trigger_m for row in group),
        })
    reductions = [row["none"]["missing_columns"] - row["unet"]["after"]["missing_columns"] for row in records]
    best = int(np.argmax(reductions))
    failure = max((i for i in range(len(records)) if i != best), default=best,
                  key=lambda i: (not records[i]["unet"]["adopted"], records[i]["none"]["missing_columns"]))
    report = {"cases": len(records), "device": str(device), "trigger_gap_m": trigger_m,
              "aggregates": aggregates, "by_original_gap": by_original_gap,
              "illustrated_cases": [records[i]["sample"] for i in (best, failure)], "records": records}
    (args.output / "first_step_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    visualize([examples[best], examples[failure]], args.output / "first_step_cases.png")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
