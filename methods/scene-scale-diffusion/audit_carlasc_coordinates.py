"""Test whether sequence-local CarlaSC poses support a shared town coordinate system."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate
from scipy.signal import fftconvolve


GRID = (128, 128, 8)
CELL = 0.4
STATIC = ((1,), (6, 7), (8,))


def reference(directory):
    labels = np.fromfile(directory / "ground_truth.label", "<u4").reshape(GRID)
    valid = np.fromfile(directory / "eval_counts.bin", "<f4").reshape(GRID) > 0
    static = np.stack([(np.isin(labels, group) & valid).any(axis=2) for group in STATIC])
    return static, valid.any(axis=2)


def pose(index, sequence, frame):
    raw = np.loadtxt(index / f"{sequence}-poses.txt")[frame].reshape(3, 4)
    planar = np.eye(3)
    planar[:2, :2] = raw[:2, :2]
    planar[:2, 2] = raw[:2, 3]
    return planar


def corr(a, b):
    return fftconvolve(a.astype(np.float32), b[::-1, ::-1].astype(np.float32))


def estimate_transform(source, target):
    static_src, valid_src = source
    static_tgt, valid_tgt = target
    best = (-1, None, None)
    minimum_overlap = 0.30 * min(int(valid_src.sum()), int(valid_tgt.sum()))
    for angle in range(-180, 180, 5):
        def rotated(array):
            return rotate(array, angle, reshape=False, order=0, prefilter=False)

        aligned_valid = rotated(valid_src)
        area = corr(valid_tgt, aligned_valid)
        match = np.zeros_like(area)
        union = np.zeros_like(area)
        for src, tgt in zip(static_src, static_tgt, strict=True):
            aligned = rotated(src)
            intersection = corr(tgt, aligned)
            match += intersection
            union += corr(valid_tgt, aligned) + corr(tgt, aligned_valid) - intersection
        score = np.divide(match, union, where=(union > 1) & (area >= minimum_overlap),
                          out=np.full_like(area, -1))
        xy = np.unravel_index(score.argmax(), score.shape)
        if score[xy] > best[0]:
            best = (float(score[xy]), angle, (np.asarray(xy) - (GRID[0] - 1)) * CELL)
    _, angle, shift = best
    if angle is None:
        raise ValueError("No rotation produced sufficient common valid area")
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    transform = np.array([[cos, -sin, shift[0]], [sin, cos, shift[1]], [0, 0, 1]])
    return transform, angle


def compare(source, target, transform):
    static_src, valid_src = source
    static_tgt, valid_tgt = target
    center = (GRID[0] - 1) / 2
    x, y = np.indices(GRID[:2])
    target_xy = np.stack(((x - center) * CELL, (y - center) * CELL, np.ones_like(x))).reshape(3, -1)
    source_xy = (np.linalg.inv(transform) @ target_xy)[:2] / CELL + center
    indices = np.rint(source_xy).astype(int).reshape(2, *GRID[:2])
    within = ((indices >= 0) & (indices < GRID[0])).all(axis=0)
    a, b = indices.clip(0, GRID[0] - 1)
    overlap = within & valid_src[a, b] & valid_tgt
    intersection, union = 0, 0
    per_class = {}
    for name, src, tgt in zip(("building", "road", "sidewalk"), static_src, static_tgt, strict=True):
        matches = int((src[a, b] & tgt & overlap).sum())
        occupied = int(((src[a, b] | tgt) & overlap).sum())
        per_class[name] = matches / occupied if occupied else None
        intersection += matches
        union += occupied
    return {
        "shared_valid_columns": int(overlap.sum()),
        "static_iou": intersection / union if union else None,
        "classes": per_class,
    }


def nearest_moved_frame(index, sequence, transform, reference_centers):
    xy = np.loadtxt(index / f"{sequence}-poses.txt")[:, [3, 7]]
    reference_xy = xy @ transform[:2, :2].T + transform[:2, 2]
    distance = np.linalg.norm(reference_xy[:, None] - reference_centers, axis=2)
    distance[np.linalg.norm(xy - xy[0], axis=1) < 5] = np.inf
    sample, reference = np.unravel_index(distance.argmin(), distance.shape)
    if not np.isfinite(distance[sample, reference]):
        raise ValueError(f"No position at least five metres from the fit frame: {sequence}")
    return int(sample), int(reference), float(distance[sample, reference])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-registration"))
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for town in ("Town07", "Town10"):
        base = town + "_Heavy"
        ref0, ref120 = (reference(args.data / f"{base}-{frame:06d}") for frame in (0, 120))
        ref0_pose = pose(args.index, base, 0)
        ref120_pose = pose(args.index, base, 120)
        result[town] = {
            "within_route_reference": compare(ref0, ref120, np.linalg.inv(ref120_pose)),
            "cross_route": {},
        }
        for traffic in ("Medium", "Light"):
            sequence = f"{town}_{traffic}"
            src0, src120 = (reference(args.data / f"{sequence}-{frame:06d}") for frame in (0, 120))
            transform, angle = estimate_transform(src0, ref0)
            projected = np.linalg.inv(ref120_pose) @ transform @ pose(args.index, sequence, 120)
            frame, ref_index, predicted_distance = nearest_moved_frame(
                args.index, sequence, transform, np.stack((ref0_pose[:2, 2], ref120_pose[:2, 2]))
            )
            check_path = args.data / f"{sequence}-{frame:06d}"
            near_validation = {
                "reference_frame": (0, 120)[ref_index],
                "source_frame": frame,
                "predicted_center_distance_m": predicted_distance,
            }
            if (check_path / "eval_counts.bin").is_file():
                relative = np.linalg.inv((ref0_pose, ref120_pose)[ref_index]) @ transform @ pose(
                    args.index, sequence, frame
                )
                near_validation.update(compare(reference(check_path), (ref0, ref120)[ref_index], relative))
            result[town]["cross_route"][sequence] = {
                "identity_at_frame_0": compare(src0, ref0, np.eye(3)),
                "candidate_rotation_degrees": angle,
                "candidate_translation_m": transform[:2, 2].tolist(),
                "registered_at_frame_0": compare(src0, ref0, transform),
                "validation_at_frame_120": compare(src120, ref120, projected),
                "validation_at_predicted_nearby_frame": near_validation,
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
