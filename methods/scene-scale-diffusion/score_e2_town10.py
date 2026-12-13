"""Score archived SSD and PDD predictions for CarlaSC Town10 Light 000609."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_e2_first_frame import ROAD, read_state, road_columns, save_figure
from prepare_e2 import blocks, class_iou, geometry, pdd_quantize


SAMPLE = "Town10_Light-000609"
CLASSES = ("building", "barrier", "other", "pedestrian", "pole", "road", "ground", "sidewalk", "vegetation", "vehicle")
MASK_AXES = (1, 3, 5)


def metrics(prediction, truth, valid):
    labels = {name: lambda volume, index=index: volume == index for index, name in enumerate(CLASSES, 1)}
    per_class = class_iou(prediction, truth, valid, labels)
    included = [entry["iou"] for entry in per_class.values() if entry["iou"] is not None]
    occupancy = class_iou(prediction, truth, valid, {"occupied": lambda volume: volume != 0})["occupied"]
    return {"valid_voxels": int(valid.sum()), "occupancy_iou": occupancy["iou"], "occupancy_counts": occupancy,
            "semantic_miou": sum(included) / len(included), "classes_in_miou": len(included),
            "road_iou": per_class["road"]["iou"], "per_class": per_class}


def score(args):
    meta = json.loads((args.frame / "frame.json").read_text(encoding="utf-8"))
    run = json.loads((args.ssd / "run.json").read_text(encoding="utf-8"))
    if (run["frame"] != meta or not meta["scene"].startswith("Cartesian/Test/Town10_Light/")
            or meta["frame"] != "000609" or run["observation_percent"] != 100):
        raise ValueError("Expected the unthinned SSD run for Town10 Light 000609")
    shape, lower, upper = geometry(args.frame / "params.json")
    pdd_meta = json.loads(args.bundle.with_name("manifest.json").read_text(encoding="utf-8"))
    if (pdd_meta["sample_id"] != SAMPLE or hashlib.sha256(args.bundle.read_bytes()).hexdigest() != pdd_meta["bundle_sha256"]
            or not np.allclose(lower, pdd_meta["geometry"]["origin_xyz_m"])
            or not np.allclose(upper, pdd_meta["geometry"]["maximum_xyz_m"])):
        raise ValueError("Unexpected archived PDD sample, hash, or physical bounds")
    website = json.loads(args.pdd_manifest.read_text(encoding="utf-8"))
    if (website["coordinates"]["axes"] != "XYZ" or pdd_meta["geometry"]["axes"] != ["x", "y", "z"]
            or [label["name"].lower() for label in website["labels"][1:]] != list(CLASSES)):
        raise ValueError("PDD axis or label schema differs from SSD")
    pdd_fine, pdd_source = read_state(website, args.pdd_manifest.parent, "V3-reference", (lower, upper), sample_id=SAMPLE)
    with np.load(args.bundle, allow_pickle=False) as bundle:
        coarse, medium, truth, fine_valid, medium_ref = (bundle[k] for k in
                                                         ("coarse", "medium", "truth", "valid", "medium_reference"))
    predicted, target, ssd_valid, hits = (np.load(args.ssd / (k + ".npy"), allow_pickle=False) for k in
                                          ("prediction", "ground_truth", "valid_mask", "observation"))
    if not (predicted.shape == target.shape == ssd_valid.shape == hits.shape == shape
            and pdd_fine.shape == truth.shape == fine_valid.shape == tuple(size * 2 for size in shape)
            and fine_valid.dtype == ssd_valid.dtype == bool):
        raise ValueError("Unexpected native array shapes or mask types")
    fine_supported = blocks(fine_valid, shape).any(axis=MASK_AXES)
    shared = ssd_valid & fine_supported
    if not np.array_equal(fine_supported, ssd_valid) or not np.array_equal(
            ssd_valid, np.fromfile(args.frame / "eval_counts.bin", dtype="<f4").reshape(shape) > 0):
        raise ValueError("Native support domains disagree after projection to SSD")

    methods = {
        "ssd_final_on_native_reference": metrics(predicted, target, ssd_valid),
        "pdd_medium_on_native_reference": metrics(medium, medium_ref, blocks(fine_valid, medium.shape).any(axis=MASK_AXES)),
        "pdd_fine_on_native_reference": metrics(pdd_fine, truth, fine_valid),
    }
    for key in ("occupancy_iou", "semantic_miou"):
        if not np.isclose(methods["ssd_final_on_native_reference"][key], run[key]):
            raise ValueError(f"Archived SSD run differs from decoded arrays: {key}")
    projected_truth, projected_pdd = (
        pdd_quantize(np.where(fine_valid, volume, 0), shape, range(1, 11)) for volume in (truth, pdd_fine)
    )
    common = {
        "ssd_final": metrics(predicted, projected_truth, shared),
        "pdd_fine_projected": metrics(projected_pdd, projected_truth, shared),
        "native_ssd_reference_vs_projected_fine_reference": metrics(target, projected_truth, shared),
    }
    report = {
        "scope": "One paired E2 window; no pooling with other methods or frames.", "frame": meta,
        "inputs": {"ssd": "Original sparse LiDAR hits", "pdd": "Scene-derived coarse semantic grid"},
        "ssd_seed": run["seed"], "pdd_seed": website["states"][f"{SAMPLE}/V3-reference"]["seed"],
        "pdd_bundle_sha256": pdd_meta["bundle_sha256"], "pdd_fine_source": pdd_source,
        "common_grid": {"shape_xyz": shape, "origin_xyz_m": lower.tolist(), "upper_xyz_m": upper.tolist(),
                        "valid_voxels": int(shared.sum()), "projection": "Mask fine cells before taking the most frequent nonzero label in each 2x2x2 block, ties go to the lowest ID. Both predictions use the projected fine reference; free excluded from semantic mIoU, classes with empty union skipped."},
        "native_grid_scores": methods, "common_grid_scores": common,
    }
    valid_xy = shared.any(axis=2)
    panels = {"SSD LiDAR hits": (hits.astype(bool) & shared).any(axis=2),
              "SSD prediction": ((predicted == ROAD) & shared).any(axis=2),
              "SSD reference": ((target == ROAD) & shared).any(axis=2),
              "PDD fine reference": road_columns(truth, fine_valid, valid_xy.shape),
              "PDD S1 coarse input": road_columns(coarse, fine_valid, valid_xy.shape),
              "PDD S2 medium prediction": road_columns(medium, fine_valid, valid_xy.shape),
              "PDD S3 fine prediction (V3)": road_columns(pdd_fine, fine_valid, valid_xy.shape)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save_figure(args.report.with_suffix(".png"), panels, valid_xy, title="Town10 Light / 000609", roi=None)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "ssd", "pdd-manifest", "bundle", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    score(parser.parse_args())
