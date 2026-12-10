"""Prepare a separately scored CarlaOcc Town10HD SSD pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from route_audit import write_json


FRAMES = ("0000", "0593", "0999")
SEQUENCE = "Town10HD_Opt_Seq07"
SHAPE = (128, 128, 8)
LOWER = np.array([-25.6, -25.6, -2.0])
UPPER = np.array([25.6, 25.6, 1.0])
CLASS_MAP = {
    1: 6, 2: 8, 3: 1, 4: 2, 5: 2, 6: 5, 7: 5, 8: 5, 9: 9, 10: 7,
    12: 4, 13: 4, 14: 10, 15: 10, 16: 10, 17: 3, 18: 10, 19: 10,
    20: 3, 21: 3, 22: 3, 23: 3, 24: 6, 25: 7, 26: 3, 27: 3, 28: 2, 29: 3,
}
MASK_NOTE = ("All cells in the shared declared Cartesian crop. Outside-of-crop excluded. "
             "Empty cells are implicit in the published sparse mesh occupancy; no CarlaSC counts mask.")


def read_ply(path):
    with path.open("rb") as file:
        fields = []
        found_ascii = False
        for line in file:
            parts = line.decode("ascii").split()
            if parts[:2] == ["format", "ascii"]:
                found_ascii = True
            if parts[:1] == ["property"]:
                fields.append(parts[-1])
            if parts == ["end_header"]:
                break
        if not found_ascii or fields[:3] != ["x", "y", "z"]:
            raise ValueError(f"Unexpected PLY convention: {path}")
        table = np.loadtxt(file, ndmin=2)
    if table.shape[1] != len(fields) or not np.isfinite(table).all():
        raise ValueError(f"Invalid LiDAR values: {path}")
    return fields, table


def decode_check(encoded, occupied_cells, xyz, origin, size, semantic_tags):
    shape = np.array(encoded.shape)
    indices = np.floor((xyz - origin) / size).astype(int)
    within = ((indices >= 0) & (indices < shape)).all(axis=1)
    xyz_index = tuple(indices[within].T)
    common = occupied_cells[xyz_index]
    values = encoded[xyz_index][common]
    tags = semantic_tags[within][common]
    if not len(tags):
        raise ValueError("The semantic LiDAR and occupancy are not co-located")
    return {
        "compared_colocated_points": len(tags),
        "agree_divisor_1000": int((values // 1000 == tags).sum()),
        "agree_divisor_2048": int((values // 2048 == tags).sum()),
    }


def adapt(source, destination, sequence, frame, position):
    point_fields, points = read_ply(source / "lidar.ply")
    if point_fields != ["x", "y", "z", "I"]:
        raise ValueError(f"Unexpected LiDAR fields: {point_fields}")
    fields, semantic = read_ply(source / "semantic_lidar.ply")
    with np.load(source / "occupancy.npz", allow_pickle=False) as occ:
        sparse = occ["occupancy"].astype(int)
        origin, size, native_shape = occ["voxel_origin"], float(occ["voxel_size"]), tuple(occ["volume_size"])
    if native_shape[:2] != SHAPE[:2] or not np.allclose(origin[:2], LOWER[:2]) or not np.isclose(size, 0.4):
        raise ValueError("Unexpected CarlaOcc horizontal grid")
    if origin[2] > LOWER[2] or origin[2] + native_shape[2] * size < UPPER[2]:
        raise ValueError("The SSD vertical crop extends outside the declared ground truth")
    indices = tuple(sparse[:, :3].T)
    if np.unique(sparse[:, :3], axis=0).shape[0] != len(sparse):
        raise ValueError("Duplicate occupied indices")
    encoded = np.zeros(native_shape, dtype=np.uint16)
    present = np.zeros(native_shape, dtype=bool)
    encoded[indices], present[indices] = sparse[:, 3], True
    proof = decode_check(encoded, present, semantic[:, :3], origin, size,
                         semantic[:, fields.index("ObjTag")].astype(int))
    if proof["agree_divisor_2048"] <= proof["agree_divisor_1000"]:
        raise ValueError("The raw panoptic encoding is not corroborated by semantic LiDAR")
    tags = sparse[:, 3] >> 11
    if not set(np.unique(tags)).issubset(CLASS_MAP):
        raise ValueError(f"Unsupported semantic IDs in pilot: {set(np.unique(tags)) - CLASS_MAP.keys()}")
    native_semantic = np.zeros(native_shape, dtype=np.uint8)
    native_semantic[indices] = [CLASS_MAP[tag] for tag in tags]
    target_heights = LOWER[2] + (np.arange(SHAPE[2]) + 0.5) * (UPPER[2] - LOWER[2]) / SHAPE[2]
    source_slices = np.floor((target_heights - origin[2]) / size).astype(int)
    target = native_semantic[:, :, source_slices]
    within = ((points[:, :3] >= LOWER) & (points[:, :3] < UPPER)).all(axis=1)
    if not within.any() or not target.any():
        raise ValueError("The common spatial crop is empty")
    classes, class_counts = np.unique(target, return_counts=True)

    destination.mkdir(parents=True, exist_ok=True)
    points.astype("<f4").tofile(destination / "velodyne.bin")
    target.astype("<u4").tofile(destination / "ground_truth.label")
    np.ones(SHAPE, dtype="<f4").tofile(destination / "eval_counts.bin")
    write_json(destination / "params.json", {"grid_size": SHAPE, "coordinates": "cartesian",
                                            "min_bound": LOWER.tolist(), "max_bound": UPPER.tolist(),
                                            "label_encoding": "ssd_canonical"})
    write_json(destination / "frame.json", {"dataset": "CarlaOcc external pilot",
                                           "scene": f"CarlaOcc/{sequence}/cartesian", "frame": frame,
                                           "evaluation_mask": MASK_NOTE})
    return {
        "frame": frame, "position_xy_m": position.tolist(), "semantic_decode_check": proof,
        "input_points_cropped": int(within.sum()), "target_occupied_cells": int((target > 0).sum()),
        "native_voxel_origins_m": origin.tolist(), "sampled_native_z_indices": source_slices.tolist(),
        "ssd_target_class_counts": dict(zip(classes.tolist(), class_counts.tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sequence", default=SEQUENCE)
    parser.add_argument("--frames", nargs="+", default=FRAMES)
    args = parser.parse_args()
    poses = np.loadtxt(args.source / "poses.txt")
    frames = []
    for frame in args.frames:
        matches = poses[poses[:, 0] == int(frame)]
        if len(matches) != 1:
            raise ValueError(f"Expected one pose for frame {frame}")
        position = matches[0, 1:].reshape(4, 4)[:2, 3]
        source = args.source / frame
        if frame == "0000" and not source.is_dir():
            source = args.source
        frames.append(adapt(source, args.output / f"{args.sequence}-{frame}", args.sequence, frame, position))
    xy = np.asarray([row["position_xy_m"] for row in frames])
    distances = np.linalg.norm(xy[:, None] - xy, axis=2)[np.triu_indices(len(frames), k=1)]
    write_json(args.report, {
        "dataset": "CarlaOcc external evaluation", "sequence": args.sequence,
        "semantic_decode": "Upper five bits (integer division by 2048), as in the source and cross-checked on all three frames.",
        "semantic_decoder_source": "https://github.com/fengyi233/carlaocc/blob/main/utils/data_converter.py",
        "semantic_labels_source": "https://github.com/fengyi233/carlaocc/blob/main/utils/labels.py",
        "canonical_class_map": CLASS_MAP, "resampling": "Nearest native voxel at each SSD z cell center.",
        "evaluation_mask": MASK_NOTE, "minimum_pairwise_center_distance_m": float(distances.min()) if len(distances) else None,
        "frames": frames,
    })
    write_json(args.manifest, {"scope": f"CarlaOcc external evaluation: {len(frames)} windows in {args.sequence}.",
                               "model_seed": 42, "thinning_seed": 0,
                               "windows": [{"sequence": args.sequence, "frame": frame, "split": "external"}
                                           for frame in args.frames]})


if __name__ == "__main__":
    main()
