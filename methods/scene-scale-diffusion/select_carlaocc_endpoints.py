"""Freeze road endpoint annotations from the reference and unthinned LiDAR only."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from endpoint_exposure import candidates
from evaluate_structure import CLASS_IDS, road_path
from route_audit import write_json


def choose_pair(hits, target, valid):
    road = (target == CLASS_IDS["road"]) & valid
    road_bev = road.any(axis=2)
    observed_road = (road & hits).any(axis=2)
    anchors = {}
    for x, y in np.argwhere(observed_road):
        if not (4 <= x < road.shape[0] - 4 and 4 <= y < road.shape[1] - 4):
            continue
        if not road_bev[x - 1:x + 2, y - 1:y + 2].all():
            continue
        tile = int(x) // 6, int(y) // 6
        support = int(observed_road[x - 2:x + 3, y - 2:y + 3].sum())
        anchors[tile] = max(anchors.get(tile, (0, ())), (support, (int(x), int(y))))

    options = []
    for (a_hits, a), (b_hits, b) in combinations(anchors.values(), 2):
        distance = float(np.linalg.norm(np.subtract(a, b)) * 0.4)
        if 12 <= distance <= 24:
            options.append((abs(distance - 20), -min(a_hits, b_hits), a, b))

    bounds = np.array([-25.6, -25.6, -2.0]), np.array([25.6, 25.6, 1.0])
    for _, _, a, b in sorted(options):
        reference_path = road_path(road_bev, a, b, None, radius_cells=0)
        if reference_path["status"] != "connected":
            continue
        pair = (a, b, None, "connected")
        geometry = candidates(hits, bounds, {"observed-road": pair})["observed-road"]
        if geometry[0] and geometry[1]:
            return {"observed-road": pair}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--data", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    if args.annotations.exists():
        parser.error("The annotations are already frozen.")
    annotations = {}
    if args.data:
        from complete_scene import prepare_frame

        for folder in sorted(args.data.iterdir()):
            if (folder / "frame.json").is_file():
                hits, target, valid = prepare_frame(folder, {label: label for label in range(11)})
                annotations[folder.name] = choose_pair(hits.astype(bool), target, valid)
    else:
        for folder in sorted(args.reference.iterdir()):
            original = folder / "original-100"
            if original.is_dir():
                hits, target, valid = (np.load(original / f"{key}.npy", allow_pickle=False)
                                       for key in ("observation", "ground_truth", "valid_mask"))
                annotations[folder.name] = choose_pair(hits.astype(bool), target, valid)
    if not annotations:
        parser.error("No reference windows found.")
    if not any(annotations.values()):
        parser.error("No connected reference pairs met the selection criteria.")
    write_json(args.annotations, annotations)


if __name__ == "__main__":
    main()
