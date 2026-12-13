"""Score the four E2 SSD/PDD windows on the shared CarlaSC grid."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from prepare_e2 import blocks, class_iou, geometry, pdd_quantize


WINDOWS = {
    "Town07_Heavy-000000": ("carlasc-e2", "pilot/town07-heavy-000000"),
    "Town10_Light-000609": ("carlasc-route-audit", "route-audit/Town10_Light-000609"),
    "Town07_Light-001424": ("carlasc-ssd4-extra", "ssd4-town07-light/seed-42/Town07_Light-001424"),
    "Town10_Medium-000000": ("carlasc-ssd4", "pilot/town10-medium-000000"),
}
CLASSES = ("free", "building", "barrier", "other", "pedestrian", "pole",
           "road", "ground", "sidewalk", "vegetation", "vehicle")
METHODS = ("ssd_final", "pdd_fine_projected")
METRICS = ("occupancy_iou", "road_iou", "semantic_miou")
BLOCK_AXES = (1, 3, 5)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_bytes(path, descriptor):
    data = path.read_bytes()
    if len(data) != descriptor["bytes"] or hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
        raise ValueError(f"File hash or byte count differs from index: {path}")
    return data


def read_grid(repo, descriptor):
    path = repo / descriptor["path"]
    raw = gzip.decompress(checked_bytes(path, descriptor))
    if hashlib.sha256(raw).hexdigest() != descriptor["decoded_sha256"]:
        raise ValueError(f"Decoded grid hash differs from index: {path}")
    return np.frombuffer(raw, np.uint8).reshape(descriptor["shape"])


def metrics(prediction, truth, valid):
    labels = {name: lambda volume, i=i: volume == i for i, name in enumerate(CLASSES) if i}
    per_class = class_iou(prediction, truth, valid, labels)
    ious = [entry["iou"] for entry in per_class.values() if entry["iou"] is not None]
    occupancy = class_iou(prediction, truth, valid, {"occupied": lambda volume: volume != 0})["occupied"]
    return {
        "valid_voxels": int(valid.sum()), "occupancy_iou": occupancy["iou"], "occupancy_counts": occupancy,
        "road_iou": per_class["road"]["iou"], "semantic_miou": mean(ious) if ious else None,
        "classes_in_miou": len(ious), "per_class": per_class,
    }


def score_window(repo, case, record, frame_dir, run_dir, website, lut):
    shape, lower, upper = geometry(frame_dir / "params.json")
    context = read_json(frame_dir / "frame.json")
    run = read_json(run_dir / "run.json")
    scene = f"Cartesian/{record['split']}/{record['sequence']}/cartesian"
    if (context["scene"] != scene or context["frame"] != record["frame"] or run["frame"] != context
            or run["seed"] != 42 or run["observation_percent"] != 100
            or run["observation_pattern"] != "original" or tuple(run["shape_xyz"]) != shape):
        raise ValueError(f"Unexpected SSD frame or observation settings: {case}")
    if shape != (128, 128, 8):
        raise ValueError(f"Unexpected SSD grid: {case}")

    index = read_json(repo / "experiments/pdd-final/e2" / record["index"])
    if index["case"] != case:
        raise ValueError(f"Unexpected PDD index: {case}")
    grids = index["remote_arrays"]
    pdd_fine = read_grid(repo, grids["V3-reference"])
    fine_truth = read_grid(repo, grids["truth" if "truth" in grids else "GT"])
    pdd_state = website["states"][f"{case}/V3-reference"]
    if (pdd_state["decoded_sha256"] != grids["V3-reference"]["decoded_sha256"]
            or pdd_state["storage_order"] != "C" or tuple(pdd_state["shape"]) != pdd_fine.shape
            or not np.allclose(pdd_state["origin_xyz"], lower)
            or not np.allclose(np.array(pdd_state["origin_xyz"]) + pdd_fine.shape
                               * np.array(pdd_state["voxel_size_xyz"]), upper)):
        raise ValueError(f"PDD grid metadata does not align with SSD: {case}")

    fine_shape = tuple(2 * axis for axis in shape)
    mask_descriptor = record["original_carlasc"]["fine_mask"]
    if "valid" in grids:
        fine_mask = read_grid(repo, grids["valid"])
        if hashlib.sha256(fine_mask.tobytes()).hexdigest() != mask_descriptor["sha256"]:
            raise ValueError(f"Published PDD mask differs from indexed raw mask: {case}")
    else:
        mask_path = frame_dir.with_name(frame_dir.name + "-fine") / f"{record['frame']}.bin"
        fine_mask = np.frombuffer(checked_bytes(mask_path, mask_descriptor), np.uint8).reshape(fine_shape)
    if (fine_truth.shape != fine_shape or pdd_fine.shape != fine_shape or fine_mask.shape != fine_shape
            or not np.isin(fine_mask, (0, 1)).all() or int(fine_mask.sum()) != record["fine_valid_xyz"]):
        raise ValueError(f"Unexpected PDD grid or mask: {case}")
    fine_mask = fine_mask.astype(bool)

    prediction, ssd_truth, ssd_mask = (np.load(run_dir / f"{name}.npy", allow_pickle=False)
                                      for name in ("prediction", "ground_truth", "valid_mask"))
    official_ssd_mask = np.fromfile(frame_dir / "eval_counts.bin", dtype="<f4").reshape(shape) > 0
    raw_truth = np.fromfile(frame_dir / "ground_truth.label", dtype="<u4").reshape(shape)
    if (ssd_mask.dtype != bool or not np.array_equal(ssd_mask, official_ssd_mask)
            or not np.array_equal(ssd_truth[ssd_mask], lut[raw_truth[ssd_mask]]) or prediction.shape != shape):
        raise ValueError(f"SSD arrays differ from the official reference or geometry: {case}")
    if any(np.any((grid < 0) | (grid >= len(CLASSES))) for grid in (prediction, pdd_fine, fine_truth)):
        raise ValueError(f"Unexpected semantic label ID: {case}")

    pdd_support = blocks(fine_mask, shape).any(axis=BLOCK_AXES)
    shared = pdd_support & ssd_mask
    if int(pdd_support.sum()) != record["projected_pdd_support_xyz"] or not shared.any():
        raise ValueError(f"Unexpected PDD support or empty shared domain: {case}")
    native_ssd = metrics(prediction, ssd_truth, ssd_mask)
    for key in ("occupancy_iou", "semantic_miou"):
        if not np.isclose(native_ssd[key], run[key]):
            raise ValueError(f"Recomputed native SSD score differs from archived run: {case}/{key}")

    projected_truth, projected_pdd = (
        pdd_quantize(np.where(fine_mask, grid, 0), shape, range(1, len(CLASSES)))
        for grid in (fine_truth, pdd_fine)
    )
    return {
        "frame": context, "ssd_run": run_dir.relative_to(repo).as_posix(), "ssd_seed": run["seed"],
        "pdd_state": pdd_state["id"], "pdd_seed": pdd_state["seed"],
        "pdd_prediction_sha256": grids["V3-reference"]["decoded_sha256"],
        "pdd_truth_sha256": grids["truth" if "truth" in grids else "GT"]["decoded_sha256"],
        "ssd_prediction_npy_sha256": hashlib.sha256((run_dir / "prediction.npy").read_bytes()).hexdigest(),
        "grid": {"axes": "XYZ", "shape": shape, "lower_m": lower.tolist(), "upper_m": upper.tolist()},
        "support": {"pdd_fine": int(fine_mask.sum()), "pdd_projected": int(pdd_support.sum()),
                    "ssd_native": int(ssd_mask.sum()), "shared": int(shared.sum()),
                    "ssd_only": int((ssd_mask & ~pdd_support).sum()),
                    "pdd_only": int((pdd_support & ~ssd_mask).sum())},
        "native_ssd_scores": native_ssd,
        "common_grid_scores": {
            "ssd_final": metrics(prediction, projected_truth, shared),
            "pdd_fine_projected": metrics(projected_pdd, projected_truth, shared),
            "native_ssd_reference_vs_projected_fine_reference": metrics(ssd_truth, projected_truth, shared),
        },
    }


def score(repo, ssd_config, pdd_config):
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in (ssd_config, pdd_config)]
    mapping = configs[0]["learning_map"]
    if mapping != configs[1]["learning_map"]:
        raise ValueError("SSD and PDD raw-to-semantic learning maps differ")
    lut = np.array([mapping[i] for i in range(len(mapping))], dtype=np.uint8)
    website = read_json(repo / "docs/project-site/pdd/data/manifest.json")
    if (website["coordinates"]["axes"] != "XYZ" or website["coordinates"]["up"] != "+Z"
            or {label["id"]: label["name"].lower() for label in website["labels"]}
            != {i: name for i, name in enumerate(CLASSES)}
            or {i: name.lower() for i, name in configs[0]["label_to_names"].items()}
            != dict(enumerate(CLASSES))):
        raise ValueError("Unexpected axis convention or semantic class mapping")
    # Resolve the UTF-8 index by contents so the same script works in either checkout locale.
    catalog = read_json(repo / "experiments/pdd-final/e2/交接总索引.json")["windows"]
    runs = repo / "outputs/scene-scale-diffusion/structure-consistency"
    windows = {
        case: score_window(repo, case, catalog[case], repo / "data" / dataset / case,
                           runs / run / "original-100", website, lut)
        for case, (dataset, run) in WINDOWS.items()
    }
    return {
        "protocol": {
            "support": "Intersection of native SSD validity and any valid PDD fine cell per 2x2x2 block.",
            "projection": "Mode of valid nonzero fine labels, ties broken by lowest class ID.",
            "reference": "The projected PDD fine reference for both predictions.",
            "semantic_miou": "Mean of non-free classes with nonempty union.",
            "aggregate": "Equal weight per window.",
            "inputs": {"ssd": "Original sparse LiDAR hits", "pdd": "Scene-derived coarse semantic grid"},
        },
        "windows": windows,
        "four_window_macro": {
            method: {metric: mean(row["common_grid_scores"][method][metric] for row in windows.values())
                     for metric in METRICS}
            for method in METHODS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "ssd-config", "pdd-config", "report"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.repo.resolve(), args.ssd_config, args.pdd_config)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
