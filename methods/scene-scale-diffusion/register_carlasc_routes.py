"""Register CarlaSC route-local static maps and validate on frames held out of fitting."""

import argparse
import itertools
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from audit_carlasc_coordinates import GRID, STATIC
from fetch_completion_frame import RemoteZipReader, frame_files


CELL_M = 0.8
MINIMUM_OVERLAP_FRACTION = 0.20
LABEL_NAMES = ("building", "road", "sidewalk")


def fetch_route(data, index, sequence):
    inventory = json.loads((index / f"{sequence}-frames.json").read_text(encoding="utf-8"))
    available = np.array(sorted(map(int, inventory["frames"])))
    poses = np.loadtxt(index / f"{sequence}-poses.txt")
    xy = poses[available][:, [3, 7]]
    chosen = [0]
    for row in range(1, len(xy)):
        if np.linalg.norm(xy[row] - xy[chosen[-1]]) >= 8:
            chosen.append(row)
    if len(chosen) > 22:
        chosen = [chosen[row] for row in np.linspace(0, len(chosen) - 1, 22, dtype=int)]
    records = [{"frame": int(available[row]), "partition": "check" if offset % 3 == 1 else "fit"}
               for offset, row in enumerate(chosen)]
    with RemoteZipReader(inventory["archive"]) as reader, zipfile.ZipFile(reader) as archive:
        for record in records:
            frame = f"{record['frame']:06d}"
            destination = data / f"{sequence}-{frame}"
            destination.mkdir(parents=True, exist_ok=True)
            sources = frame_files(inventory["scene"], frame)
            for name in ("ground_truth.label", "eval_counts.bin"):
                path = destination / name
                if not path.is_file():
                    payload = archive.read(sources[name])
                    temporary = path.with_suffix(path.suffix + ".partial")
                    temporary.write_bytes(payload)
                    temporary.replace(path)
    return sequence, records


def collect_static_points(data, index, sequence, frames, partition):
    poses = np.loadtxt(index / f"{sequence}-poses.txt").reshape(-1, 3, 4)
    groups = [[] for _ in range(1 + len(STATIC))]
    bounds_min = np.array([-25.6, -25.6, -2.0])
    cell = np.array([0.4, 0.4, 0.375])
    for record in frames:
        if record["partition"] != partition:
            continue
        frame = record["frame"]
        path = data / f"{sequence}-{frame:06d}"
        labels = np.fromfile(path / "ground_truth.label", "<u4").reshape(GRID)
        valid = np.fromfile(path / "eval_counts.bin", "<f4").reshape(GRID) > 0
        for group, mask in zip(groups, (valid, *(valid & np.isin(labels, kinds) for kinds in STATIC)), strict=True):
            # Project all supported height layers after applying the full 3-D pose.
            xyz = (np.argwhere(mask) + 0.5) * cell + bounds_min
            pose = poses[frame]
            moved = xyz @ pose[:2, :3].T + pose[:2, 3]
            group.append(np.unique(np.floor(moved / (CELL_M / 2)).astype(int), axis=0))
    return tuple(np.unique(np.concatenate(group), axis=0) * (CELL_M / 2) + CELL_M / 4
                 for group in groups)


def rigid(angle, shift=(0, 0)):
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[cos, -sin, shift[0]], [sin, cos, shift[1]], [0, 0, 1]])


def raster(points, transform=None):
    if transform is not None:
        points = tuple(group @ transform[:2, :2].T + transform[:2, 2] for group in points)
    indexed = tuple(np.floor(group / CELL_M + 1e-9).astype(int) for group in points)
    lower, upper = indexed[0].min(axis=0), indexed[0].max(axis=0)
    masks = np.zeros((len(indexed), *(upper - lower + 1)), dtype=np.float32)
    for mask, group in zip(masks, indexed, strict=True):
        mask[tuple((group - lower).T)] = 1
    return masks, lower


def correlation(target, source):
    return fftconvolve(target, source[::-1, ::-1])


def fit_angle(src_points, target, target_lower, angle, feature_balanced=False):
    source, source_lower = raster(src_points, rigid(angle))
    common = correlation(target[0], source[0])
    min_overlap = MINIMUM_OVERLAP_FRACTION * min(source[0].sum(), target[0].sum())
    intersection = np.zeros_like(common)
    union = np.zeros_like(common)
    class_score = np.zeros_like(common)
    class_weight = np.zeros_like(common)
    for a, b in zip(target[1:], source[1:], strict=True):
        agreement = correlation(a, b)
        coverage = correlation(a, source[0]) + correlation(target[0], b) - agreement
        intersection += agreement
        union += coverage
        if feature_balanced:
            substantial = coverage >= 100
            class_score += np.divide(agreement, coverage, where=substantial, out=np.zeros_like(common))
            class_weight += substantial
    if feature_balanced:
        score = np.divide(class_score, class_weight, where=(common >= min_overlap) & (class_weight >= 2),
                          out=np.full_like(common, -1))
    else:
        score = np.divide(intersection, union, where=(common >= min_overlap) & (union > 10),
                          out=np.full_like(common, -1))
    xy = np.array(np.unravel_index(score.argmax(), score.shape))
    shift = xy - np.array(source.shape[1:]) + 1 + target_lower - source_lower
    return float(score[tuple(xy)]), angle, (shift * CELL_M).tolist()


def fit_transform(src_points, tgt_points, feature_balanced=False):
    target, target_lower = raster(tgt_points)
    coarse = sorted((fit_angle(src_points, target, target_lower, angle, feature_balanced)
                     for angle in range(-180, 180, 10)), reverse=True)
    refinements = sorted({angle + delta for _, angle, _ in coarse[:3] for delta in range(-8, 9, 2)})
    candidates = sorted(coarse + [fit_angle(src_points, target, target_lower, angle, feature_balanced)
                                  for angle in refinements], reverse=True)
    return candidates[0]


def compare(src_points, tgt_points, transform):
    source, source_lower = raster(src_points, transform)
    target, target_lower = raster(tgt_points)
    start = np.maximum(source_lower, target_lower)
    end = np.minimum(source_lower + source.shape[1:], target_lower + target.shape[1:])
    if (end <= start).any():
        return {"overlap_m2": 0, "static_iou": None, "class_iou": {}}

    def patch(array, origin):
        x, y = (slice(a - o, b - o) for a, b, o in zip(start, end, origin, strict=True))
        return array[:, x, y].astype(bool)

    a, b = patch(source, source_lower), patch(target, target_lower)
    same_support = a[0] & b[0]
    intersections = ((a[1:] & b[1:]) & same_support).sum(axis=(1, 2))
    unions = ((a[1:] | b[1:]) & same_support).sum(axis=(1, 2))
    return {
        "overlap_m2": round(float(same_support.sum() * CELL_M ** 2), 2),
        "overlap_fraction": float(same_support.sum() / min(source[0].sum(), target[0].sum())),
        "static_iou": float(intersections.sum() / unions.sum()) if unions.sum() else None,
        "class_iou": {name: float(hit / total) if total else None
                      for name, hit, total in zip(LABEL_NAMES, intersections, unions, strict=True)},
    }


def static_maps(data, index, selection):
    return {sequence: {split: collect_static_points(data, index, sequence, frames, split)
                       for split in ("fit", "check")} for sequence, frames in selection.items()}


def audit(maps, selection):
    results = {}
    for town in ("Town07", "Town10"):
        heavy, light, medium = (f"{town}_{density}" for density in ("Heavy", "Light", "Medium"))
        pairs = {}
        transforms = {}
        for target, source in itertools.combinations((heavy, light, medium), 2):
            score, angle, shift = fit_transform(maps[source]["fit"], maps[target]["fit"])
            transform = rigid(angle, shift)
            transforms[target, source] = transform
            check_score, check_yaw, check_shift = fit_transform(maps[source]["check"], maps[target]["check"])
            check_transform = rigid(check_yaw, check_shift)
            footprint = maps[source]["check"][0]
            displacement = footprint @ (transform[:2, :2] - check_transform[:2, :2]).T
            displacement += transform[:2, 2] - check_transform[:2, 2]
            record = {
                "yaw_degrees": angle,
                "translation_m": shift,
                "search_fit_iou": score,
                "fit": compare(maps[source]["fit"], maps[target]["fit"], transform),
                "heldout": compare(maps[source]["check"], maps[target]["check"], transform),
                "heldout_identity": compare(maps[source]["check"], maps[target]["check"], np.eye(3)),
                "independent_heldout_refit": {
                    "yaw_degrees": check_yaw,
                    "translation_m": check_shift,
                    "score": check_score,
                    "median_footprint_disagreement_m": float(np.median(np.linalg.norm(displacement, axis=1))),
                    "maximum_footprint_disagreement_m": float(np.max(np.linalg.norm(displacement, axis=1))),
                },
            }
            pairs[f"{source}_to_{target}"] = record
            print(town, source, "->", target, record["heldout"], flush=True)
        via_light = transforms[heavy, light] @ transforms[light, medium]
        direct = transforms[heavy, medium]
        cycle_error = np.linalg.inv(direct) @ via_light
        results[town] = {
            "pairs": pairs,
            "cycle_translation_m": float(np.linalg.norm(cycle_error[:2, 2])),
            "cycle_yaw_degrees": float(np.rad2deg(np.arctan2(cycle_error[1, 0], cycle_error[0, 0]))),
            "within_route": {seq: compare(maps[seq]["fit"], maps[seq]["check"], np.eye(3))
                             for seq in (heavy, light, medium)},
        }
    return {"grid_resolution_m": CELL_M, "fit_minimum_overlap_fraction": MINIMUM_OVERLAP_FRACTION,
            "frame_selection": selection, "towns": results}


def fuse_maps(first, second, transform):
    return tuple(np.vstack((a, b @ transform[:2, :2].T + transform[:2, 2]))
                 for a, b in zip(first, second, strict=True))


def refine(maps, baseline):
    for town, audit_result in baseline["towns"].items():
        heavy = f"{town}_Heavy"
        routes = [f"{town}_{density}" for density in ("Light", "Medium")]

        def strength(route):
            fit = audit_result["pairs"][f"{route}_to_{heavy}"]["fit"]
            return (fit["static_iou"] or 0) * np.sqrt(fit.get("overlap_fraction", 0))

        anchor, tested = sorted(routes, key=strength, reverse=True)
        anchor_fit = audit_result["pairs"][f"{anchor}_to_{heavy}"]
        other_fit = audit_result["pairs"][f"{tested}_to_{heavy}"]
        anchor_pose = rigid(anchor_fit["yaw_degrees"], anchor_fit["translation_m"])
        fused_fit = fuse_maps(maps[heavy]["fit"], maps[anchor]["fit"], anchor_pose)
        fused_check = fuse_maps(maps[heavy]["check"], maps[anchor]["check"], anchor_pose)
        score, yaw, translation = fit_transform(maps[tested]["fit"], fused_fit)
        candidate = rigid(yaw, translation)
        original = rigid(other_fit["yaw_degrees"], other_fit["translation_m"])
        audit_result["fused_fit"] = {
            "anchor_sequence": anchor,
            "tested_sequence": tested,
            "yaw_degrees": yaw,
            "translation_m": translation,
            "fit_score": score,
            "heldout_vs_fused": compare(maps[tested]["check"], fused_check, candidate),
            "direct_fit_heldout_vs_fused": compare(maps[tested]["check"], fused_check, original),
            "heldout_vs_heavy": compare(maps[tested]["check"], maps[heavy]["check"], candidate),
            "heldout_vs_second_anchor": compare(maps[tested]["check"], maps[anchor]["check"],
                                               np.linalg.inv(anchor_pose) @ candidate),
        }
        if town == "Town07":
            score, yaw, translation = fit_transform(maps[tested]["fit"], fused_fit, feature_balanced=True)
            balanced = rigid(yaw, translation)
            audit_result["fused_fit"]["feature_balanced"] = {
                "yaw_degrees": yaw,
                "translation_m": translation,
                "fit_score": score,
                "heldout_vs_fused": compare(maps[tested]["check"], fused_check, balanced),
            }
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-multiframe"))
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Extract public static labels before fitting")
    parser.add_argument("--refine-from", type=Path, help="Test a fused-anchor fit after the pairwise audit")
    args = parser.parse_args()
    if args.fetch:
        sequences = [f"Town{town}_{density}" for town in ("07", "10")
                     for density in ("Heavy", "Medium", "Light")]
        args.data.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=len(sequences)) as pool:
            fetched = dict(pool.map(lambda seq: fetch_route(args.data, args.index, seq), sequences))
        (args.data / "frames.json").write_text(json.dumps(fetched, indent=2) + "\n", encoding="utf-8")
    selection = json.loads((args.data / "frames.json").read_text(encoding="utf-8"))
    maps = static_maps(args.data, args.index, selection)
    if args.refine_from:
        baseline = json.loads(args.refine_from.read_text(encoding="utf-8"))
        if baseline["frame_selection"] != selection or baseline["grid_resolution_m"] != CELL_M:
            raise ValueError("The pairwise audit uses a different dataset or map resolution")
        result = refine(maps, baseline)
    else:
        result = audit(maps, selection)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
