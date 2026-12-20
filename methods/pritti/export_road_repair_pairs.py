"""Export aligned road repair pairs from trusted local PrITTI feature caches."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import pickle
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import binary_dilation, label

from road_repair_geometry import (
    BUILDINGS, GROUND, PIXEL_M, SEAM, SIZE, box_vertices, footprint, height_context,
)

SPLITS = {"train": (0, 2, 4, 5, 6), "val": (3, 7), "test": (9, 10)}
KINDS = ("gap", "narrow", "shift", "intact", "termination", "building")


def read_template(annotations):
    root = ET.parse(annotations).getroot()
    box = next(item.find("vertices") for item in root if item.findtext("label") == "car")
    return np.fromstring(box.findtext("data"), sep=" ").reshape(-1, 3)


def read_cache(path):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def load_frame(path, template, bounds):
    raw = read_cache(path / "ground_raster.gz")
    layers = []
    for name in GROUND:
        height, invalid = raw[name]["data"], raw[name]["mask"]
        if height.shape != (SIZE, SIZE) or invalid.dtype != bool or not np.array_equal(invalid, np.isnan(height)):
            raise ValueError(f"Unexpected raster mask or shape in {path}/{name}")
        valid = height[~invalid]
        if valid.size and (not np.isfinite(valid).all() or valid.min() < bounds[name]["z_min"] - 1e-4
                           or valid.max() > bounds[name]["z_max"] + 1e-4):
            raise ValueError(f"Height outside cached meter bounds in {path}/{name}")
        layers.append(height)
    objects = read_cache(path / "objects_vector.gz")
    buildings = np.zeros((SIZE, SIZE), dtype=bool)
    for name in BUILDINGS:
        item = objects[name]
        for state in item["states"][item["mask"]]:
            footprint(buildings, box_vertices(state, template))
    return np.stack(layers), buildings, sum(int(item["mask"].sum()) for item in objects.values())


def complete_cut(section, center, depth, kind):
    components, _ = label(section)
    corridor = components == components[SEAM, center]
    geometry = corridor[SEAM - max(20, depth + 4):SEAM + 20]
    widths = geometry.sum(axis=1)
    if (widths < 5).any() or (widths > 76).any() or (np.abs(np.diff(widths)) > 8).any():
        return None
    if (geometry[:, 0] | geometry[:, -1]).any():
        return None
    # Retain only consecutive lateral cross-sections to avoid junction branches.
    if not np.all((geometry[:, 1:] & ~geometry[:, :-1]).sum(axis=1) == 1):
        return None
    centers = (geometry @ np.arange(section.shape[1])) / widths
    start = np.polyfit(np.arange(12), centers[:12], 1)[0]
    end = np.polyfit(np.arange(12), centers[-12:], 1)[0]
    if kind in ("long_gap", "long_oblique_gap"):
        angle = np.degrees(abs(np.arctan(np.polyfit(np.arange(len(centers)), centers, 1)[0])))
        if (angle >= 35) != (kind == "long_oblique_gap"):
            return None
    else:
        bend = np.degrees(abs(np.arctan(end) - np.arctan(start)))
        if (bend >= 15) != (kind == "curve_gap"):
            return None
    cols = np.flatnonzero(corridor[SEAM - depth:SEAM].any(axis=0))
    left, right = max(0, cols[0] - 2), min(section.shape[1], cols[-1] + 3)
    remaining = section.copy()
    remaining[SEAM - depth:SEAM, left:right] = False
    links, _ = label(remaining)
    upper = links[SEAM - depth - 1, left:right][corridor[SEAM - depth - 1, left:right]]
    lower = links[SEAM, left:right][corridor[SEAM, left:right]]
    if not upper.size or not lower.size or np.intersect1d(upper, lower).size:
        return None
    return left, right


def make_pair(layers, buildings, kind, rng):
    road = np.isfinite(layers[-1])
    long_gap = kind in ("long_gap", "long_oblique_gap")
    full_cut = kind in ("full_gap", "curve_gap") or long_gap
    for row in map(int, rng.permutation(np.arange(48, 209, 8))):
        # The source sample's lower row represents the original block's outer edge.
        if kind == "building":
            nearby = binary_dilation(road[row], iterations=20)
            centers = np.flatnonzero(buildings[row - 8:row].any(axis=0) & nearby & ~road[row])
        elif kind == "termination":
            centers = np.flatnonzero(road[row] & ~road[row - 10:row].any(axis=0))
        else:
            centers = np.flatnonzero(road[row] & road[row - 1])
        if not centers.size:
            continue
        center = int(rng.choice(centers))
        left = int(np.clip(center - rng.integers(44, 85), 0, SIZE - 128))
        col = center - left
        section = np.s_[row - SEAM:row + SEAM, left:left + 128]
        complete = road[section]
        building = buildings[section]
        damaged_height = layers[-1][section].copy()
        edit = np.zeros_like(complete)
        depth = int(rng.integers(16, 25) if long_gap else rng.integers(4, 15))
        radius = int(rng.integers(6, 17))
        c0, c1 = max(0, col - radius), min(128, col + radius + 1)
        if full_cut:
            cut = complete_cut(complete, col, depth, kind)
            if cut is None:
                continue
            c0, c1 = cut
        if kind in ("gap", "narrow", "shift"):
            connected, _ = label(complete)
            crossing = np.intersect1d(connected[SEAM, c0:c1], connected[SEAM - depth - 2, c0:c1])
            if not np.any(crossing > 0):
                continue
        if kind == "narrow":
            edge_row = complete[SEAM - 1]
            edges = np.flatnonzero(edge_row & ~(np.r_[False, edge_row[:-1]]
                                                & np.r_[edge_row[1:], False]))
            edges = edges[np.abs(edges - col) <= 20]
            if not edges.size:
                continue
            edge = int(rng.choice(edges))
            c0, c1 = max(0, edge - 5), min(128, edge + 6)
        elif kind in ("termination", "building"):
            c0, c1, depth = max(0, col - 3), min(128, col + 4), 8
        edit[SEAM - depth:SEAM, c0:c1] = True
        target_cells = np.count_nonzero(complete & edit)
        if kind in ("termination", "building") and target_cells > 4:
            continue
        if kind == "intact" and target_cells < 20:
            continue
        if full_cut or kind in ("gap", "narrow", "shift"):
            box = np.s_[SEAM - depth:SEAM, c0:c1]
            original = damaged_height[box].copy()
            damaged_height[box] = np.nan
            if kind == "shift":
                delta = int(rng.integers(3, 9))
                if rng.integers(2):
                    damaged_height[box][:, delta:] = original[:, :-delta]
                else:
                    damaged_height[box][:, :-delta] = original[:, delta:]
                damaged_height[edit & building & ~complete] = np.nan
        damaged = np.isfinite(damaged_height)
        if kind in ("gap", "narrow", "shift") and np.count_nonzero(complete & ~damaged) < 12:
            continue
        visible, nearest = height_context(layers[:-1, section[0], section[1]], damaged_height)
        if not np.array_equal(complete[~edit], damaged[~edit]):
            raise AssertionError("Synthetic change outside edit region")
        return {
            "complete": complete, "damaged": damaged, "edit": edit, "building": building,
            "visible_m": visible, "nearest_road_m": nearest, "complete_road_m": layers[-1][section],
            "damaged_road_m": damaged_height,
        }, [row - SEAM, left]
    return None


def export_split(cache, template, bounds, split, count, stride, seed):
    rng = np.random.default_rng(seed)
    groups = [f"2013_05_28_drive_{drive:04d}_sync" for drive in SPLITS[split]]
    frames = []
    for name in groups:
        candidates = sorted((cache / name / "train").iterdir(), key=lambda item: int(item.name))
        frames.extend(candidates[int(rng.integers(min(stride, len(candidates))))::stride])
    rng.shuffle(frames)
    quota = {kind: count // len(KINDS) + int(index < count % len(KINDS)) for index, kind in enumerate(KINDS)}
    min_per_kind = Counter()
    pairs, records = [], []
    for path in frames:
        if not all((path / name).is_file() for name in ("ground_raster.gz", "objects_vector.gz")):
            continue
        layers, buildings, objects = load_frame(path, template, bounds)
        for kind in sorted(KINDS, key=lambda key: min_per_kind[key] - quota[key]):
            if min_per_kind[kind] >= quota[kind]:
                continue
            sample = make_pair(layers, buildings, kind, rng)
            if sample is None:
                continue
            pair, origin = sample
            pairs.append(pair)
            records.append({"frame": path.relative_to(cache).as_posix(), "kind": kind,
                            "origin_row_col": origin, "objects": objects})
            min_per_kind[kind] += 1
            break
        if len(pairs) == count:
            break
    if len(pairs) != count:
        raise RuntimeError(f"{split}: need {quota}, constructed {dict(min_per_kind)} from {len(frames)} frames")
    arrays = {key: np.stack([pair[key] for pair in pairs]) for key in pairs[0]}
    return arrays, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True, help="KITTI-360 drive 0003 bbox XML")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(1008, 240, 240), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--seed", type=int, default=51)
    args = parser.parse_args()
    if min(args.counts) < len(KINDS) or args.stride < 1:
        parser.error("Each count must be at least six and stride must be positive")
    template = read_template(args.annotations)
    bounds = json.loads((args.cache / "min_max_values.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"pixel_m": PIXEL_M, "row_direction": "-X", "col_direction": "+Y",
                "first_original_row": SEAM, "source_split": "train", "seed": args.seed,
                "stride": args.stride, "splits": {}, "adjacent_cache_checks": {}}
    for split, count in zip(SPLITS, args.counts):
        drive = SPLITS[split][0]
        group = args.cache / f"2013_05_28_drive_{drive:04d}_sync" / "train"
        ids = sorted(int(path.name) for path in group.iterdir())
        id_set = set(ids)
        first = next(frame for frame in ids if frame + 1 in id_set)
        checks = []
        for frame in (first, first + 1):
            layers, buildings, objects = load_frame(group / str(frame), template, bounds)
            checks.append({"frame": str(frame), "road_cells": int(np.isfinite(layers[-1]).sum()),
                           "building_cells": int(buildings.sum()), "objects": objects})
        manifest["adjacent_cache_checks"][split] = checks
        arrays, records = export_split(args.cache, template, bounds, split, count, args.stride, args.seed)
        np.savez_compressed(args.output / f"{split}.npz", **arrays)
        manifest["splits"][split] = records
        print(f"{split}: {len(records)} pairs, {dict(Counter(row['kind'] for row in records))}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
