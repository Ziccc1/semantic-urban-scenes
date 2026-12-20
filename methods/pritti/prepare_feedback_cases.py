"""Rank candidate KITTI-360 windows from the held-out repair sequences."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from scipy.ndimage import label

from expanded_road_repair_test import read_poses
from export_road_repair_pairs import read_cache


def road_type(road):
    components, _ = label(road)
    entry = components[0]
    ids = np.unique(entry[(entry > 0)])
    ids = [i for i in ids if np.count_nonzero(entry == i) >= 4]
    if not ids:
        # A near-edge road that does not touch the cut is a negative control
        # candidate; the actual endpoint must still be reviewed in the data.
        if road[8:32, 48:208].any() and not road[:4, 48:208].any():
            return "possible_end"
        return None
    region = components == max(ids, key=lambda i: np.count_nonzero(entry == i))
    first_rows = region[:64]
    if not first_rows[40:].any():
        return "possible_end"
    groups = np.count_nonzero(first_rows & ~np.pad(first_rows[:, :-1], ((0, 0), (1, 0))), axis=1)
    if np.count_nonzero(groups > 1) >= 8:
        return "junction"
    initial_columns = np.nonzero(first_rows[:12])[1]
    forward_columns = np.nonzero(first_rows[-12:])[1]
    return ("curve" if len(forward_columns) and abs(initial_columns.mean() - forward_columns.mean()) >= 16
            else "straight")


def choose(args):
    root = args.repository
    cache = root / "outputs/pritti-3d/cache/autoencoder_cache"
    poses = read_poses(args.poses)
    old = json.loads((root / "outputs/pritti-outpaint/batch-100/state.json").read_text())["samples"]
    extra = json.loads((root / "outputs/pritti-road-repair/holdout-generated/selection.json").read_text())["samples"]
    excluded = [poses[key][:2, 3] for key in (*old, *extra) if key in poses]
    blocks = defaultdict(list)
    for key, pose in poses.items():
        sequence, split, frame = key.split("/")
        if sequence.removesuffix("_sync").split("_")[-1] not in ("0009", "0010") or split != "train":
            continue
        xy = pose[:2, 3]
        if excluded and np.linalg.norm(np.asarray(excluded) - xy, axis=1).min() < 64:
            continue
        folder = cache / key
        if (folder / "ground_raster.gz").is_file() and (folder / "objects_vector.gz").is_file():
            block = tuple(map(int, np.floor(xy / 128)))
            blocks[block].append((key, xy, folder))

    rng = random.Random(208)
    groups = sorted(blocks)
    rng.shuffle(groups)
    for rows in blocks.values():
        rng.shuffle(rows)
    candidates = []
    occupied = set()
    while groups and len(candidates) < args.limit:
        remaining = []
        for block in groups:
            while blocks[block]:
                key, xy, folder = blocks[block].pop()
                cell = tuple(np.floor(xy / args.spacing).astype(int))
                if cell in occupied:
                    continue
                raster = read_cache(folder / "ground_raster.gz")
                road = ~raster["road"]["mask"]
                kind = road_type(road)
                if kind is None:
                    continue
                if kind == "possible_end":
                    if args.task == "screen":
                        continue
                    # Require observed non-road terrain in front of the putative end.
                    ground = np.logical_or.reduce([~raster[k]["mask"] for k in ("ground", "terrain", "sidewalk")])
                    columns = np.nonzero(road[8:32, 48:208])[1]
                    if not len(columns):
                        continue
                    center = 48 + int(np.median(columns))
                    if ground[:8, center - 10:center + 11].mean() < .5:
                        continue
                occupied.add(cell)
                sequence, split, frame = key.split("/")
                candidates.append({"id": f"{sequence[-9:-5]}-{frame}", "source": key,
                                   "features": folder.relative_to(root).as_posix(),
                                   "space_block": list(block), "xy_m": xy.tolist(), "road_type_hint": kind,
                                   "road_type_reviewed": False, "near_edge_road_cells": int(road[0].sum()),
                                   "seeds": [0], "score_candidates": False})
                break
            if blocks[block]:
                remaining.append(block)
            if len(candidates) >= args.limit:
                break
        groups = remaining
    if len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate ID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "rollout":
        quotas = {"straight": 10, "curve": 10, "junction": 10, "possible_end": 10}
        selected = []
        for kind, quota in quotas.items():
            group = [row for row in candidates if row["road_type_hint"] == kind][:quota]
            if len(group) < quota:
                print(f"{kind}: {len(group)}/{quota} available")
            for row in group[:3]:
                row["seeds"] = [0, 73, 314]
            selected.extend(group)
        candidates = selected
    manifest = {"task": args.task, "cases": candidates, "spacing_grid_m": args.spacing,
                "block_size_m": 128, "excluded_distance_m": 64, "seed_for_selection": 208}
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(candidates)} candidates in {len({tuple(row['space_block']) for row in candidates})} blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--spacing", type=float, default=16)
    parser.add_argument("--task", choices=("screen", "rollout"), default="screen")
    choose(parser.parse_args())


if __name__ == "__main__":
    main()
