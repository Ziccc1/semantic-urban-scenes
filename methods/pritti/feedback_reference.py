"""Construct and score a hidden +X road reference from aligned KITTI-360 windows."""
import argparse
import json
from pathlib import Path

import numpy as np

from expanded_road_repair_test import read_poses
from export_road_repair_pairs import read_cache
from feedback_evaluation import control_pairs
from feedback_geometry import score_endpoints
from road_repair_geometry import GROUND


def homogeneous(pose):
    return np.vstack((pose, (0, 0, 0, 1)))


def project_ground(source, transform, shape):
    layers = np.stack([source[name]["data"] for name in GROUND])
    heights = np.where(np.isfinite(layers), layers, np.inf)
    labels = np.argmin(heights, axis=0)
    height = heights.min(axis=0)
    rows, cols = np.where(np.isfinite(height))
    xyz = np.stack((64 - rows * .25, -32 + cols * .25, height[rows, cols], np.ones(len(rows))))
    x, y, z, _ = transform @ xyz
    # Only this hidden, eight-meter strip is used for fidelity scoring.
    r, c = np.rint((72 - x) / .25).astype(int), np.rint((y + 32) / .25).astype(int)
    inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1]) & (x > 64)
    return r[inside], c[inside], z[inside], (labels[rows, cols] == 4)[inside]


def build(args):
    poses = read_poses(args.poses)
    info = build_reference(args.repository, poses, args.sample, args.output)
    print(json.dumps(info))


def build_reference(repository, poses, sample, output):
    cache = repository / "outputs/pritti-3d/cache/autoencoder_cache"
    origin = homogeneous(poses[sample])
    to_origin = np.linalg.inv(origin)
    sequence = sample.split("/")[0]
    nearby = []
    for name, pose in poses.items():
        if not name.startswith(sequence + "/") or name == sample:
            continue
        local = to_origin @ homogeneous(pose)
        x, y = local[:2, 3]
        if 12 <= x <= 65 and abs(y) < 40 and (cache / name / "ground_raster.gz").is_file():
            nearby.append((abs(x - 36) + abs(y), name, local))
    selected = sorted(nearby, key=lambda item: (item[0], item[1]))[:12]
    if not selected:
        raise ValueError("No adjacent ground cache available in front of this sample")
    shape = (32, 256)
    hits = np.zeros(shape, dtype=np.int32)
    road_hits = np.zeros(shape, dtype=np.int32)
    heights = np.zeros(shape, dtype=np.float64)
    for _, name, transform in selected:
        r, c, z, road = project_ground(read_cache(cache / name / "ground_raster.gz"), transform, shape)
        np.add.at(hits, (r, c), 1)
        np.add.at(road_hits, (r, c), road)
        np.add.at(heights, (r[road], c[road]), z[road])
    # Require repeated observations and discard uncertain road/nonroad labels.
    valid = (hits >= 2) & ((road_hits >= .75 * hits) | (road_hits <= .25 * hits))
    road = np.full(shape, np.nan)
    supported = valid & (road_hits > 0) & (road_hits >= .75 * hits)
    road[supported] = heights[supported] / road_hits[supported]
    if not valid.any():
        raise ValueError("Adjacent caches provide no repeatedly observed reference cells")
    output.mkdir(parents=True, exist_ok=True)
    original = read_cache(cache / sample / "ground_raster.gz")["road"]
    anchor = np.where(original["mask"][0], np.nan, original["data"][0])
    np.savez_compressed(output / "reference.npz", road=road, valid=valid, observations=hits, anchor=anchor)
    info = {"sample": sample, "cut_x_m": 64, "reference_x_m": [64.25, 72],
            "reference_sources": [entry[1] for entry in selected], "valid_cells": int(valid.sum()),
            "road_cells": int(supported.sum()), "valid_fraction": float(valid.mean())}
    (output / "reference.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def build_batch(args):
    poses = read_poses(args.poses)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = []
    for case in manifest["cases"]:
        try:
            info = build_reference(args.repository, poses, case["source"], args.output / case["id"])
            status = "valid" if info["valid_fraction"] >= .35 and (
                info["road_cells"] >= 32 or case["road_type_hint"] == "possible_end") else "sparse"
        except ValueError as error:
            status, info = "unavailable", {"sample": case["source"], "reason": str(error)}
        rows.append({"id": case["id"], "status": status, "road_type_hint": case["road_type_hint"], **info})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{sum(row['status'] == 'valid' for row in rows)}/{len(rows)} reference windows meet coverage criteria")


def direction(road):
    rows = np.arange(max(0, len(road) - 16), len(road))
    centers = [np.flatnonzero(road[row]) for row in rows]
    samples = [(row, columns.mean()) for row, columns in zip(rows, centers) if len(columns) >= 4]
    if len(samples) < 8:
        return None
    r, c = np.asarray(samples).T
    return float(np.degrees(np.arctan(np.polyfit(-r, c, 1)[0])))


def score_reference(package, before, road):
    truth, valid = package["road"], package["valid"]
    anchor = package["anchor"] if "anchor" in package else before
    adopted = road[96:128]
    target, predicted = np.isfinite(truth) & valid, np.isfinite(adopted) & valid
    union = (target | predicted).sum()
    shared = target & predicted
    exact = np.where(valid, adopted, np.nan)
    truth_merged = np.vstack((truth, anchor))
    observed = np.vstack((exact, before))
    mask = np.zeros_like(truth_merged, dtype=bool)
    mask[1:32] = True
    pairs = control_pairs(truth_merged, mask)
    target_angle, predicted_angle = direction(target), direction(predicted)
    return {"valid_cells": int(valid.sum()), "road_iou": float(shared.sum() / union) if union else None,
               "entry_direction_error_deg": abs(target_angle - predicted_angle)
               if target_angle is not None and predicted_angle is not None else None,
               "predicted_edge_road_cells": int(predicted[-4:].sum()), "reference_edge_road_cells": int(target[-4:].sum()),
               "height_error_p95_m": float(np.percentile(np.abs(truth[shared] - adopted[shared]), 95))
               if shared.any() else None, "connections": score_endpoints(observed, pairs)}


def score(args):
    with np.load(args.reference) as package, np.load(args.step) as result:
        key = "adopted" if "adopted" in result else "first"
        metrics = score_reference(package, result["previous"][0], result[key])
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def score_batch(args):
    index = json.loads((args.references / "index.json").read_text(encoding="utf-8"))
    rows = []
    for case in index:
        if case["status"] != "valid":
            continue
        with np.load(args.references / case["id"] / "reference.npz") as package:
            for branch in sorted((args.runs / case["id"]).glob("*/summary.json")):
                report = json.loads(branch.read_text(encoding="utf-8"))
                record = {"id": case["id"], "kind": case["road_type_hint"], "strategy": report["strategy"],
                          "seed": report["seed"], "start_status": report["steps"][0]["status"]}
                evidence = branch.parent / "step-01/roads.npz"
                if evidence.is_file():
                    with np.load(evidence) as result:
                        record.update(score_reference(package, result["previous"][0], result["adopted"]))
                rows.append(record)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{sum('road_iou' in row for row in rows)}/{len(rows)} branches supply a first-step result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    command = actions.add_parser("build")
    command.add_argument("repository", type=Path)
    command.add_argument("poses", type=Path)
    command.add_argument("sample")
    command.add_argument("output", type=Path)
    command.set_defaults(run=build)
    command = actions.add_parser("build-batch")
    command.add_argument("repository", type=Path)
    command.add_argument("poses", type=Path)
    command.add_argument("manifest", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=build_batch)
    command = actions.add_parser("score")
    command.add_argument("reference", type=Path)
    command.add_argument("step", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=score)
    command = actions.add_parser("score-batch")
    command.add_argument("references", type=Path)
    command.add_argument("runs", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=score_batch)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
