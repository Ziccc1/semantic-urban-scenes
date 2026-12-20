"""Evaluate locked single-step PrITTI generation on its actual decoded road evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from abc_step import MIN_MISSING_RUN_COLUMNS
from road_repair_geometry import BUILDINGS, PIXEL_M, SIZE, footprint
from road_repair_inference import repair_arrays
from road_repair_model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, threshold = load_model(args.checkpoint, args.device)
    selection = json.loads((args.screen / "selection.json").read_text())["samples"]
    visualization = args.screen / "run/visualizations/seed_0"
    rows = {}
    for path in visualization.glob("scene_*_step_1/record.json"):
        record = json.loads(path.read_text())
        scene = path.parent.name.split("_")[1]
        sample = "/".join(Path(record["sample"]).parts[-3:])
        if sample not in selection or sample in rows or record["strategy"] != "A":
            raise ValueError(f"Unexpected screen record {path}")
        with np.load(visualization / f"seam_rasters_{scene}.npz") as archive:
            previous, generated = archive["initial"], archive["expanded"]
        buildings = np.zeros((SIZE, SIZE), dtype=bool)
        objects = np.load(path.with_name("layout.npy"), allow_pickle=True).item()["objs"]
        for item in objects:
            if item["name"] in BUILDINGS:
                footprint(buildings, item["vertices"], x_offset=32)
        _, rule = repair_arrays(previous, generated, buildings, "rule")
        _, unet = repair_arrays(previous, generated, buildings, "unet", model, threshold, args.device)
        first = record["first"]
        if first != unet["before"]:
            raise ValueError(f"Unexpected raster and record mismatch for {sample}")
        rows[sample] = {"sample": sample, "first": first, "rule": rule, "unet": unet,
                        "generation_seconds": record["seconds"]}
    if set(rows) != set(selection):
        raise ValueError(f"Pending samples: {sorted(set(selection) - set(rows))}")
    cases = [rows[sample] for sample in selection]
    trigger_gap_m = MIN_MISSING_RUN_COLUMNS * PIXEL_M
    report = {"locked": len(selection),
              "trigger_gap_m": trigger_gap_m,
              "original_road_at_seam": sum(r["first"]["crossing_columns"] + r["first"]["missing_columns"] > 0
                                           for r in cases),
              "triggered": sum(r["unet"]["reason"] != "not_triggered" for r in cases),
              "unet_adopted": sum(r["unet"]["adopted"] for r in cases),
              "unet_below_trigger_after_repair": sum(r["unet"]["adopted"] and
                                                     r["unet"]["after"]["longest_missing_run_m"] < trigger_gap_m
                                                     for r in cases),
              "records": cases}
    (args.screen / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
